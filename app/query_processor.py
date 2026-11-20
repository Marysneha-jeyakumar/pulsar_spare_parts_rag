"""Rule-based query analysis. Pure functions: no database, model or network.

The processor only normalizes text, spots part-number candidates, detects the
intent, modifiers and conservative typo fixes. It never produces catalogue facts.

Approved synonyms (app/synonyms.py) are applied here as search terms; their
equivalent/related classification is enforced in app/retrieval.py. The built-in
confident mappings for "rotor" and "speedo" were removed: they are related-only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.synonyms import EQUIVALENT, RELATED, SynonymMatch, SynonymTable, get_default_table
from app.text_matching import closest_word

# Intents -------------------------------------------------------------------
QUANTITY = "quantity"
PAGE = "page"
LISTING = "listing"
COMPATIBILITY = "compatibility"
UNSUPPORTED_INFO = "unsupported_info"  # price, stock, delivery ...
PART_NUMBER = "part_number"

_INTENT_PATTERNS: dict[str, re.Pattern[str]] = {
    QUANTITY: re.compile(r"\b(quantity|quantities|qty|how many|required|pieces)\b"),
    PAGE: re.compile(r"\bpages?\b"),
    LISTING: re.compile(r"\b(all|every|list|entire|complete|whole|everything)\b"),
    COMPATIBILITY: re.compile(
        r"\b(compatible|compatibility|fit|fits|fitting|suitable|interchangeable|"
        r"substitute|equivalent|supersede[sd]?|instead of|work with|works with)\b"
    ),
    UNSUPPORTED_INFO: re.compile(
        r"\b(price|prices|cost|mrp|how much|stock|buy|purchase|order|delivery|discount)\b"
    ),
    PART_NUMBER: re.compile(r"\bpart (number|no|code)\b|\bpartnumber\b"),
}

# Words that carry no catalogue meaning (question scaffolding and intent words).
STOPWORDS = frozenset(
    """
    a an the of for to in on at by with and or is are was were be do does did you
    your i we me my us it this that these those there any have has had get got
    what which who whom where when how why can could would should will shall
    find show tell about give need want looking look search please also
    part parts number numbers no code codes spare spares item items record records
    quantity quantities qty many much required pieces page pages contains contain
    all every list entire complete whole everything
    compatible compatibility fit fits fitting suitable interchangeable substitute
    equivalent instead work works price prices cost mrp stock buy purchase order
    delivery discount available info information details detail data catalogue
    catalog bike motorcycle motorbike vehicle one some from as if not
    something anything thing things stuff genuine original new oem quality cheap
    good best thanks thank hello hi hey urgent replace replacement
    """.split()
)

# Ordinary vehicle words that are NOT catalogue words. They are never "corrected"
# towards a catalogue word (e.g. "seat" -> "seal"). This protects customers from
# wrong guesses; it contains no catalogue facts.
NON_CATALOGUE_VEHICLE_WORDS = frozenset(
    """
    seat engine piston plug spark battery clutch cable chain sprocket tank fuel
    mirror gearbox gear bulb headlight light horn lever handle handlebar fork shock
    suspension exhaust silencer carburetor carburettor filter radiator coolant
    throttle indicator indicators mudguard fender footrest pedal stand cover
    crank crankshaft camshaft cylinder head gasket pads pad lining liner relay
    switch fuse wiring starter alternator magneto cdi coil
    """.split()
)

# Modifier pairs that contradict each other. A query modifier that conflicts with
# a record's wording (description or assembly name) prevents a confident match.
MODIFIER_GROUPS: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (frozenset({"front"}), frozenset({"rear", "back"})),
    (frozenset({"internal"}), frozenset({"external"})),
    # The full catalogue writes sides as LH / RH (50 rows each); "left"/"right" never appear in it.
    (frozenset({"left", "lh"}), frozenset({"right", "rh"})),
    (frozenset({"upper"}), frozenset({"lower"})),
    (frozenset({"inner"}), frozenset({"outer"})),
)
_ALL_MODIFIERS = frozenset(w for pair in MODIFIER_GROUPS for side in pair for w in side)
ALL_MODIFIERS = _ALL_MODIFIERS  # public name for the retriever
MODIFIER_LABELS = ("front/rear", "internal/external", "left/right", "upper/lower", "inner/outer")

MODEL_WORDS = frozenset({"pulsar", "n125", "n", "125", "00jzf7zz"})
_OTHER_MODEL_WORDS = frozenset(
    """
    apache rtr splendor platina discover dominar duke ns200 rs200 ns160 ns125
    ct100 fz r15 cbr passion glamour xtreme activa jupiter gixxer unicorn shine
    avenger boxer
    honda yamaha suzuki kawasaki ktm enfield tvs hero ducati triumph bmw harley davidson vespa piaggio
    benelli husqvarna aprilia kymco mahindra yezdi jawa cb500 cb350 cb650 mt07 mt09 mt15 ninja hayabusa
    gsxr bullet himalayan scooty access burgman
    """.split()
)
_PULSAR_RE = re.compile(r"\bpulsar\s*[-]?\s*([a-z]{0,2})\s*[-]?\s*(\d{2,3})?\b")
_SUPPORTED_MODEL_KEYS = frozenset({"n125"})
_MODEL_NUMBER_TOKENS = frozenset({"n125", "n", "125"})
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PN_TOKEN_RE = re.compile(r"^(?=[a-z0-9]*\d)[a-z0-9]{5,12}$")


@dataclass(frozen=True)
class QueryAnalysis:
    original: str
    normalized: str
    part_number_candidates: tuple[str, ...]
    phrases: tuple[str, ...]  # candidate phrases for exact-description lookup
    content_terms: tuple[str, ...]  # specific words (e.g. "axle", "oil", "seal")
    context_terms: tuple[str, ...]  # words that appear in the assembly/model name
    intents: frozenset[str]
    other_model: str | None
    corrections: dict[str, str] = field(default_factory=dict)  # every rewrite applied
    typo_corrections: dict[str, str] = field(default_factory=dict)  # fuzzy fixes only
    modifiers: tuple[str, ...] = ()  # front/rear/internal/... words in the question
    synonym_matches: tuple[SynonymMatch, ...] = ()  # approved synonym phrases found

    @property
    def related_matches(self) -> tuple[SynonymMatch, ...]:
        return tuple(m for m in self.synonym_matches if m.relation == RELATED)

    @property
    def equivalent_matches(self) -> tuple[SynonymMatch, ...]:
        return tuple(m for m in self.synonym_matches if m.relation == EQUIVALENT)

    @property
    def search_terms(self) -> tuple[str, ...]:
        return self.content_terms + self.context_terms

    @property
    def has_search_signal(self) -> bool:
        return bool(self.part_number_candidates or self.search_terms)


def normalize_part_number(value: str) -> str:
    """'dj-151041', 'Dh 201079' -> 'DJ151041', 'DH201079'."""
    return re.sub(r"[^A-Za-z0-9]", "", value).upper()


def normalize_phrase(value: str) -> str:
    """Lowercase, punctuation to spaces, collapsed whitespace."""
    return " ".join(_TOKEN_RE.findall(value.lower()))


def modifier_conflicts(query_text: str, record_text: str) -> list[tuple[str, str]]:
    """Return (query modifier, record modifier) pairs that contradict each other.

    A conflict exists when the query uses one side of a pair, the record's text
    uses the opposite side and does not also use the query's side.
    """
    query_words = set(_TOKEN_RE.findall(query_text.lower()))
    record_words = set(_TOKEN_RE.findall(record_text.lower()))
    found: list[tuple[str, str]] = []
    for left, right in MODIFIER_GROUPS:
        for mine, theirs in ((left, right), (right, left)):
            asked = query_words & mine
            opposite = record_words & theirs
            if asked and opposite and not (record_words & mine):
                found.append((sorted(asked)[0], sorted(opposite)[0]))
    return found


def unspecified_qualifiers(query_text: str, record_text: str) -> list[tuple[str, str]]:
    """Qualifiers the question asks for but the record says nothing about.

    Example: "left axle" vs "AXLE - FRONT ..." -> [("left", "left/right")]: the
    catalogue gives no left/right information, so the record must not be recommended
    as a left-side part. Contradictions (record says the opposite) are handled by
    modifier_conflicts; this covers the "silent" case.
    """
    query_words = set(_TOKEN_RE.findall(query_text.lower()))
    record_words = set(_TOKEN_RE.findall(record_text.lower()))
    missing: list[tuple[str, str]] = []
    for (left, right), label in zip(MODIFIER_GROUPS, MODIFIER_LABELS):
        both = left | right
        asked = query_words & both
        if asked and not (record_words & both):
            missing.append((sorted(asked)[0], label))
    return missing


def detect_other_model(normalized: str) -> str | None:
    """Return a mentioned motorcycle that is NOT the supported Pulsar N-125."""
    for match in _PULSAR_RE.finditer(normalized):
        if not match.group(2):
            continue  # "Pulsar" without a model number: not a different model
        suffix = (match.group(1) or "") + match.group(2)
        if suffix not in _SUPPORTED_MODEL_KEYS:
            return f"Pulsar {suffix.upper()}"
    for word in _TOKEN_RE.findall(normalized):
        if word in _OTHER_MODEL_WORDS:
            return word.upper() if any(ch.isdigit() for ch in word) else word.capitalize()
    return None


def process_query(
    question: str,
    vocabulary: frozenset[str] = frozenset(),
    context_words: frozenset[str] = frozenset(),
    synonyms: SynonymTable | None = None,
) -> QueryAnalysis:
    """Analyse a question.

    vocabulary: lowercase words found in catalogue descriptions (used for the
    conservative typo correction and plural handling). context_words: words of
    the assembly/model names, treated as low-information because every record
    shares them. synonyms: the approved dictionary; None means the configured
    default (data/synonyms.json), pass SynonymTable() to disable it.
    """
    normalized = normalize_phrase(question)
    tokens = _TOKEN_RE.findall(normalized)

    # Part-number candidates: single tokens and adjacent-token joins ("dj 151041").
    candidates: list[str] = []
    singles = [t for t in tokens if _PN_TOKEN_RE.match(t)]
    join_pairs = [(a, b) for a, b in zip(tokens, tokens[1:])
                  if a.isalpha() and len(a) <= 4 and b.isdigit() and _PN_TOKEN_RE.match(a + b)]
    consumed = {t for pair in join_pairs for t in pair}
    joined = [a + b for a, b in join_pairs]
    for token in singles + joined:
        pn = normalize_part_number(token)
        if pn not in candidates:
            candidates.append(pn)

    intents = {name for name, pattern in _INTENT_PATTERNS.items() if pattern.search(normalized)}

    table = synonyms if synonyms is not None else get_default_table()
    protected = frozenset(STOPWORDS | NON_CATALOGUE_VEHICLE_WORDS | MODEL_WORDS | _ALL_MODIFIERS)
    corrections: dict[str, str] = {}
    typo_corrections: dict[str, str] = {}
    synonym_matches: list[SynonymMatch] = []
    terms: list[str] = []
    rebuilt: list[str] = []  # the question's words after typo/plural fixes (stop words kept)
    model_reference = "pulsar" in tokens and any(
        a == "n125" or (a == "n" and b == "125") for a, b in zip(tokens, tokens[1:] + [""]))
    for text, entry in table.segments(tokens):
        if entry is not None:
            # An approved synonym phrase (longest match first). The catalogue words it
            # maps to become search terms; whether it may give a confident match
            # depends on its relation (equivalent vs related), applied in retrieval.
            synonym_matches.append(SynonymMatch(text, entry.relation, entry.id, entry.maps_to))
            corrections[text] = " ".join(entry.maps_to)
            rebuilt.extend(text.split())
            for mapped in entry.maps_to:
                if mapped not in terms:
                    terms.append(mapped)
            continue
        token = text
        if token in STOPWORDS or token in singles or token in consumed:
            rebuilt.append(token)
            continue
        word = token
        if vocabulary and word not in vocabulary and word not in protected:
            stem = word[:-1] if word.endswith("s") else word
            if stem in vocabulary:
                corrections[token] = stem
                word = stem
            else:
                fixed = closest_word(word, sorted(vocabulary), protected)
                if fixed:
                    corrections[token] = fixed
                    typo_corrections[token] = fixed
                    word = fixed
        rebuilt.append(word)
        if word.isdigit() and vocabulary and word not in vocabulary:
            continue  # a stray number that is not in any description
        if len(word) < 2 or word in STOPWORDS:
            continue
        if word in MODEL_WORDS and word not in vocabulary - context_words:
            continue
        if model_reference and word in _MODEL_NUMBER_TOKENS:
            continue  # "Pulsar N125": the supported motorcycle, not the "N125" printed on some decals
        if word in _ALL_MODIFIERS and word not in vocabulary:
            # left/right/rear/external... are not catalogue words: they are handled by the
            # modifier-conflict and missing-qualifier rules, not as search terms (a stray
            # "left" must not block an otherwise good match such as "brake rotor").
            continue
        if word not in terms:
            terms.append(word)

    context = tuple(t for t in terms if t in context_words)
    content = tuple(t for t in terms if t not in context_words)

    phrase_candidates: list[str] = []
    corrected = " ".join(rebuilt)
    for phrase in (normalized, " ".join(t for t in tokens if t not in STOPWORDS),
                   corrected, " ".join(t for t in rebuilt if t not in STOPWORDS)):
        if phrase and phrase not in phrase_candidates:
            phrase_candidates.append(phrase)

    return QueryAnalysis(
        original=question,
        normalized=normalized,
        part_number_candidates=tuple(candidates),
        phrases=tuple(phrase_candidates),
        content_terms=content,
        context_terms=context,
        intents=frozenset(intents),
        other_model=detect_other_model(normalized),
        corrections=corrections,
        typo_corrections=typo_corrections,
        modifiers=tuple(t for t in tokens if t in _ALL_MODIFIERS),
        synonym_matches=tuple(synonym_matches),
    )
