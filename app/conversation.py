"""Conversation manager for the chatbot (pure: no Streamlit, no database, no network).

What it remembers (per browser session, in memory only):
  * ONE focused part, stored as its part number only;
  * ONE pending list: ambiguous results ("which one?") or related-part suggestions
    ("did you mean?"), stored as part numbers in display order;
  * the last few turns, for display.

It never stores or reuses catalogue FACTS. Every factual answer, including follow-ups,
is produced by rewriting the customer's message into an explicit question that contains
the part number and sending it through the normal RAG pipeline (PostgreSQL records, the
approved synonym rules, grounding validation). Previous assistant text is never a source.
"""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from app import diagrams as diagram_store
from app.presenter import friendly_reason
from app.query_processor import (
    PAGE,
    PART_NUMBER,
    QUANTITY,
    QueryAnalysis,
    normalize_phrase,
)
from app.retrieval import RetrievedPart

MAX_DIAGRAMS = 4  # pictures shown for one request
MAX_REFS = 12  # remembered (part number, assembly) pairs for "show its diagram"
MAX_HISTORY = 10
PENDING_TTL = 3  # a pending list/suggestion expires after this many later turns
MAX_INPUT_CHARS = 500

# Reply kinds
ANSWER = "answer"
AMBIGUOUS = "ambiguous"
SUGGESTION = "suggestion"
CONFIRMED = "confirmed"
CLARIFY = "clarify"
REFUSAL = "refusal"
SMALLTALK = "smalltalk"
ERROR = "error"
DIAGRAM = "diagram"
ASSEMBLY_CHOICE = "assembly_choice"  # pending kinds besides AMBIGUOUS / SUGGESTION
DIAGRAM_CHOICE = "diagram_choice"

CAUTION_CONFIRMATION = (
    "Confirming only means this is the catalogue entry you meant. "
    "It does not confirm that the part is compatible with your motorcycle."
)


@dataclass(frozen=True)
class Option:
    """One selectable result. diagram_reference is used ONLY to resolve 'diagram 10'."""

    part_number: str
    diagram_reference: int
    assembly_number: int = 0
    label: str = ""  # assembly choices: the assembly name


@dataclass(frozen=True)
class DiagramView:
    """One original catalogue picture plus the verified table rows it is shown for."""

    page: int
    assembly_number: int
    assembly_name: str
    file: str
    path: str
    parts: tuple[tuple[str, str, int], ...]  # (part number, description, callout/Sr. No. from the table)
    pages: tuple[int, ...] = ()  # every PDF page that prints this picture

    @property
    def pages_text(self) -> str:
        pages = self.pages or (self.page,)
        return f"PDF page {pages[0]}" if len(pages) == 1 else "PDF pages " + ", ".join(map(str, pages))


@dataclass
class Pending:
    kind: str  # AMBIGUOUS | SUGGESTION
    options: tuple[Option, ...]
    turn: int
    reasons: tuple[str, ...]
    reply_id: int


@dataclass
class Turn:
    role: str  # user | assistant
    text: str


@dataclass
class ConversationState:
    turn: int = 0
    focus: str | None = None
    pending: Pending | None = None
    history: deque[Turn] = field(default_factory=lambda: deque(maxlen=MAX_HISTORY))
    next_reply_id: int = 1
    last_refs: tuple[tuple[str, int], ...] = ()  # (part number, assembly) of the last confident answer

    def reset(self) -> None:
        """New conversation: forget everything about the conversation."""
        self.turn = 0
        self.focus = None
        self.pending = None
        self.last_refs = ()
        self.history.clear()
        self.next_reply_id = 1


@dataclass
class ChatReply:
    kind: str
    text: str
    records: list[RetrievedPart] = field(default_factory=list)
    choices: bool = False  # numbered choice cards with buttons
    confirm: bool = False  # explicit yes/no question for a suggestion
    cautions: list[str] = field(default_factory=list)
    highlight: tuple[str, ...] = ()  # attributes the customer asked about
    assumed_part: str | None = None  # part number taken from context
    source: str = ""  # which answerer produced the text (offline / Claude / fallback)
    outcome: str = "none"
    notice: str = ""  # e.g. Claude limit reached
    reply_id: int = 0
    debug: dict[str, Any] = field(default_factory=dict)  # never contains rejected LLM text
    source_label: str = ""  # "Offline" | "Claude" | "Offline fallback" (empty for small talk/errors)
    fallback_reason: str = ""  # a safe category only, never the rejected text
    compact: bool = False  # concise follow-up: asked fact + source, not a full card
    diagrams: list[DiagramView] = field(default_factory=list)  # pictures the customer asked to see
    diagram_requested: bool = False  # True when the customer asked for a picture (toggle not needed)
    bullets: list[str] = field(default_factory=list)  # short warnings / explanations under the lead
    options: list[str] = field(default_factory=list)  # numbered non-part choices (assemblies)


AskFn = Callable[[str], Any]  # question -> RagAnswer
AnalyzeFn = Callable[[str], QueryAnalysis]

# --- message patterns (applied to normalize_phrase() output: lowercase, no punctuation) -------
_GREETING = re.compile(r"(hi|hello|hey|hiya|greetings|good (morning|afternoon|evening))( there| team| assistant)?")
_THANKS = re.compile(r"((ok|okay|great|cool|perfect|nice|awesome) )?"
                     r"(thanks|thank you|thankyou|thx|cheers|many thanks)( so much| a lot| very much| mate)?")
_BYE = re.compile(r"(bye|goodbye|see you|see ya|that s all|that is all|nothing else|i m done|exit|quit)")
_HELP = re.compile(r"(help|what can you do|how does this work|how do i use this|what do you do|options|commands)")
_RESET = re.compile(r"(start over|new conversation|reset|clear( the)? chat|forget (that|it)|new search|begin again)")
# Yes / no / selection are parsed from tokens (not one rigid pattern) so natural phrasings work:
# "yes that's it", "choose option 2", "I'll take number two", "the second one please".
_YES_WORDS = frozenset("yes yeah yep yup yea sure ok okay correct right exactly confirm confirmed "
                       "affirmative indeed definitely absolutely y".split())
_NO_WORDS = frozenset("no nope nah n wrong incorrect negative".split())
_NEGATIONS = frozenset("not never wrong incorrect nope nah".split())
_YES_PHRASES = re.compile(
    r"(that s (it|right|correct|the one|what i meant|what i want)|that is (it|right|correct|the one)|"
    r"it s (right|correct)|it is( right| correct)?|sounds (right|good)|that one|this one|go ahead|please do|"
    r"that matches|i think so|i do|please)")
_NO_PHRASES = re.compile(
    r"(that s (wrong|incorrect)|that is (wrong|incorrect)|"
    r"that s not (it|right|correct|the one|what i meant)|that is not (it|right|correct|the one)|"
    r"not (that|it|this|what i meant|the one|right|correct)( one)?|wrong one|none of (these|them))")
_SELECTORS = frozenset("number num no option choice item pick choose select pick".split())
_SELECTION_FILLER = frozenset("""
    choose chose option options number num no pick select i ll ill d id would like want take go with the one
    please item choice for let s me that this use going opt thanks thank you is be it its a an of my will got
    need think prefer yes yeah yep sure ok okay and then
""".split())
_NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4,
             "fifth": 5, "5th": 5, "sixth": 6, "6th": 6}
_DIAGRAM_REF = re.compile(r"(?:diagram|callout|ref|reference)(?: number| no)?\s*(\d+)")


def _is_yes(norm: str) -> bool:
    words = norm.split()
    if not words or len(words) > 7 or any(w in _NEGATIONS for w in words):
        return False
    return words[0] in _YES_WORDS or bool(_YES_PHRASES.fullmatch(norm))


def _is_no(norm: str) -> bool:
    words = norm.split()
    if not words or len(words) > 7:
        return False
    if words[0] in _YES_WORDS and words[0] not in _NO_WORDS and not _NO_PHRASES.search(norm):
        return False
    return words[0] in _NO_WORDS or bool(_NO_PHRASES.fullmatch(norm)) or (
        "not" in words and bool(_NO_PHRASES.search(norm)))


def _parse_selection(norm: str) -> int | str | None:
    """Return the 1-based number named in a short selection message, 'last', or None.

    The message must contain exactly one number/ordinal and nothing else except filler words.
    """
    words = norm.split()
    if not words or len(words) > 8:
        return None
    picks: list[int | str] = []
    others = 0
    for i, w in enumerate(words):
        if w.isdigit() and len(w) <= 3:
            picks.append(int(w))
        elif w in _ORDINALS:
            picks.append(_ORDINALS[w])
        elif w in _NUMBER_WORDS:
            picks.append(_NUMBER_WORDS[w])
        elif w == "last":
            picks.append("last")
        elif w == "one" and i > 0 and words[i - 1] in _SELECTORS:
            picks.append(1)  # "number one", "option one"
        elif w == "one" and len(words) == 1:
            picks.append(1)
        elif w not in _SELECTION_FILLER:
            others += 1
    return picks[0] if len(picks) == 1 and others == 0 else None

_ATTRIBUTE_PATTERNS: dict[str, re.Pattern[str]] = {
    "quantity": re.compile(r"\b(quantity|qty|how many|number required|required)\b"),
    "page": re.compile(r"\b(pages?|source|where (is|can i find) (it|this|that)|where is it listed)\b"),
    "part_number": re.compile(r"\b(part (number|no|code)|partnumber|what s the number|number of (it|this|that))\b"),
    "diagram": re.compile(r"\b(diagram|callout|call out|reference|ref)\b"),
    "description": re.compile(
        r"\b(describe|description|what is (it|this|that)|what s (it|this|that)|what does it|name|"
        r"tell me more|more (info|information|details?)|details?|about (it|this|that))\b"),
    "assembly": re.compile(r"\b(assembly|model|which bike|which motorcycle|what bike)\b"),
}
_ATTRIBUTE_ORDER = ("quantity", "page", "part_number", "diagram", "description", "assembly")
# Rewritten, fully explicit questions: they contain the part number, so the normal
# pipeline fetches and validates every fact from PostgreSQL.
_ATTRIBUTE_QUERY = {
    "quantity": "what is the quantity of {pn}",
    "page": "which page is {pn} on",
    "part_number": "what is the part number of {pn}",
    "diagram": "{pn} diagram reference",
    "description": "tell me about {pn}",
    "assembly": "tell me about {pn}",
}
# Words that only refer back to the previous part or name an attribute: they are NOT a new
# search term, so a message made of them is a follow-up.
_FOLLOWUP_FILLER = frozenset("""
    its it this that those these one ones same also too else more there here about and what tell
    info information details detail name describe description model bike motorcycle source
    reference ref diagram callout page pages where find listed located number required quantity
    assembly pulsar needed needs used uses fitted each per total
    hmm hm uh um erm err huh oh well so then now maybe perhaps actually
""".split())


def _attributes(norm: str) -> list[str]:
    return [a for a in _ATTRIBUTE_ORDER if _ATTRIBUTE_PATTERNS[a].search(norm)]


def _active_pending(state: ConversationState) -> Pending | None:
    pending = state.pending
    if pending and state.turn - pending.turn > PENDING_TTL:
        state.pending = None
        return None
    return pending


def _reply_id(state: ConversationState) -> int:
    rid = state.next_reply_id
    state.next_reply_id += 1
    return rid


def _simple(state: ConversationState, kind: str, text: str, **kw: Any) -> ChatReply:
    return ChatReply(kind=kind, text=text, reply_id=_reply_id(state), **kw)


def _highlight(analysis: QueryAnalysis | None, extra: list[str] | None = None) -> tuple[str, ...]:
    found: list[str] = list(extra or [])
    if analysis is not None:
        for intent, name in ((QUANTITY, "quantity"), (PAGE, "page"), (PART_NUMBER, "part_number")):
            if intent in analysis.intents and name not in found:
                found.append(name)
    return tuple(found)


SOURCE_LABELS = {
    "anthropic": "Claude",
    "template": "Offline",
    "template_fallback": "Offline fallback",
    "no_records": "Offline",
    "other_model": "Offline",
    "clarification": "Offline",
}


def fallback_reason(answer: Any) -> str:
    """Why the offline fallback replaced Claude: a safe category, never the rejected text."""
    if getattr(answer, "source", "") != "template_fallback":
        return ""
    problems = list(getattr(answer, "problems", None) or [])
    if any("limit reached" in p for p in problems):
        return "Claude call limit reached"
    if any(p.startswith("Anthropic") for p in problems):
        return "Claude was unavailable"
    return "Claude's answer failed the accuracy checks"


def _from_answer(state: ConversationState, answer: Any, *, assumed: str | None = None,
                 attrs: list[str] | None = None) -> ChatReply:
    """Turn a RagAnswer into a reply and update focus / pending state.

    Only plain values are copied: the RagAnswer (which may hold a rejected LLM text) is not kept.
    """
    records: list[RetrievedPart] = list(answer.records)
    outcome = answer.outcome if records else "none"
    reasons = tuple(answer.retrieval.reasons) if getattr(answer, "retrieval", None) else ()
    rid = _reply_id(state)
    if not records:
        kind = CLARIFY if answer.source == "clarification" else REFUSAL
    elif outcome == "suggestion":
        kind = SUGGESTION
    elif outcome == "ambiguous":
        kind = AMBIGUOUS
    else:
        kind = ANSWER

    state.focus = None
    state.pending = None
    if records and outcome == "confident" and len({r.part_number for r in records}) == 1:
        # one part (possibly listed in several assemblies): follow-ups refer to it
        state.focus = records[0].part_number
    if records and outcome == "confident":
        state.last_refs = tuple((r.part_number, r.assembly_number) for r in records[:MAX_REFS])
    if records and outcome in ("ambiguous", "suggestion"):
        state.pending = Pending(
            kind=AMBIGUOUS if outcome == "ambiguous" else SUGGESTION,
            options=tuple(Option(r.part_number, r.diagram_reference, r.assembly_number) for r in records),
            turn=state.turn, reasons=reasons, reply_id=rid)

    options: list[str] = []
    retrieval = getattr(answer, "retrieval", None)
    if not records and retrieval is not None and retrieval.assembly_choices:
        # "Which assembly do you mean?": the customer answers with a number (or the button).
        state.pending = Pending(
            kind=ASSEMBLY_CHOICE,
            options=tuple(Option("", 0, number, name) for number, name in retrieval.assembly_choices),
            turn=state.turn, reasons=(), reply_id=rid)
        options = [name for _number, name in retrieval.assembly_choices]

    debug = {"outcome": outcome, "source": answer.source,
             "tier": getattr(getattr(answer, "retrieval", None), "status", ""), "reasons": list(reasons)}
    return ChatReply(
        kind=kind, text=getattr(answer, "display", "") or answer.text,
        bullets=list(getattr(answer, "bullets", None) or []), options=options,
        records=records, choices=(kind == AMBIGUOUS),
        confirm=(kind == SUGGESTION), highlight=_highlight(getattr(answer, "analysis", None), attrs),
        assumed_part=assumed, source=answer.source, outcome=outcome, reply_id=rid, debug=debug,
        source_label=(
            "Claude (shortened)" if answer.source == "anthropic" and getattr(answer, "display", "")
            and getattr(answer, "display_source", "") == "presenter" else SOURCE_LABELS.get(answer.source, "")),
        fallback_reason=fallback_reason(answer))


def _details(state: ConversationState, ask: AskFn, option: Option, pending: Pending,
             confirmed_by_customer: bool) -> ChatReply:
    """The customer picked/confirmed an option: fetch its details from the database again."""
    answer = ask(f"tell me about {option.part_number}")
    if option.assembly_number:  # the chosen row only, not the part's other assemblies
        mine = [r for r in answer.records if r.assembly_number == option.assembly_number]
        if mine:
            answer.records = mine
    reply = _from_answer(state, answer)
    if reply.kind == ANSWER:
        reply.kind = CONFIRMED if (pending.kind == SUGGESTION or confirmed_by_customer) else ANSWER
    if pending.kind == SUGGESTION:
        # The original caution stays: confirming a suggestion never makes it a verified match.
        friendly = [f for f in (friendly_reason(r) for r in pending.reasons) if f]
        if friendly:
            reply.cautions.append("Note:\n" + "\n".join(f"- {f}" for f in dict.fromkeys(friendly)))
        reply.cautions.append(CAUTION_CONFIRMATION)
    return reply


def _select(norm: str, options: tuple[Option, ...]) -> int | None | str:
    """Return the chosen index, None if not a selection, or 'invalid' for an out-of-range number."""
    n = len(options)
    picked = _parse_selection(norm)
    if picked == "last":
        return n - 1
    if isinstance(picked, int):
        return picked - 1 if 1 <= picked <= n else "invalid"
    d = _DIAGRAM_REF.search(norm)
    if d:
        ref = int(d.group(1))
        hits = [i for i, o in enumerate(options) if o.diagram_reference == ref]
        return hits[0] if len(hits) == 1 else "invalid"
    return None


# ------------------------------------------------------------------ diagrams
LookupFn = Callable[[str], list[RetrievedPart]]  # part number -> its database records (no LLM)

_DIAGRAM_NOUN = re.compile(r"(diagrams?(?! (reference|ref|number|no|callout|call out|label)\b)|images?|pictures?|photos?|drawings?|illustrations?|exploded views?|"
                           r"schematics?)")
_LOCATE = re.compile(r"(where (is|does|do|can i find) (it|this|that|this part|that part|the part)( located| go| fit)?|"
                     r"(show|view|open) (me )?(its|this|that|the) assembly)")
_REQUEST_FILLER = re.compile(r"\b(show|display|view|see|open|send|give|get|can|could|you|please|me|us|the|a|an|its|it|"
                             r"this|that|of|for|in|with|diagrams?|images?|pictures?|photos?|drawings?|"
                             r"illustrations?|exploded|views?|schematics?|i|want|to|need|like|where|is|located)\b")
NO_DIAGRAM = "I don't have an original diagram for {what} in the catalogue pages I processed."
CALLOUT_NOTE = ("The number shown for each part is its callout (Sr. No.) from the parts table. I have not "
                "located the part inside the picture, so nothing is highlighted.")


def wants_diagram(norm: str) -> bool:
    return bool(_DIAGRAM_NOUN.search(norm) or _LOCATE.search(norm))


def diagram_views(records: list[RetrievedPart]) -> tuple[list[DiagramView], list[RetrievedPart]]:
    """Group records by the cached picture of their own page. Returns (views, records without picture)."""
    # Continuation pages of one assembly print the SAME picture: show it once (key = picture digest).
    groups: dict[str, list[tuple[Any, RetrievedPart]]] = {}
    missing: list[RetrievedPart] = []
    for rec in records:
        found = diagram_store.diagram_for_record(rec)
        if found is None:
            missing.append(rec)
        else:
            groups.setdefault(found.sha256 or found.file, []).append((found, rec))
    views = []
    for items in groups.values():
        found = items[0][0]
        pages = (diagram_store.pages_with_picture(found.sha256, found.assembly_number)
                 or tuple(sorted({f.page for f, _ in items})))
        views.append(DiagramView(
            page=pages[0], assembly_number=found.assembly_number, assembly_name=found.assembly_name,
            file=found.file, path=str(found.path),
            parts=tuple((r.part_number, r.description, r.diagram_reference) for _, r in items), pages=pages))
    return views, missing


def diagram_reply(state: ConversationState, records: list[RetrievedPart]) -> ChatReply:
    """A reply that shows the original diagram(s) for these database records, or says one is missing.

    Records from SEVERAL assemblies (a shared part) are ambiguous: the customer picks the assembly."""
    if len({r.assembly_number for r in records}) > 1:
        firsts: dict[int, RetrievedPart] = {}
        for r in records:
            firsts.setdefault(r.assembly_number, r)
        chosen = sorted(firsts.values(), key=lambda r: r.assembly_number)
        rid = _reply_id(state)
        labels = [f"{r.assembly_name} (PDF page {r.source_pdf_page})" for r in chosen]
        state.pending = Pending(
            kind=DIAGRAM_CHOICE,
            options=tuple(Option(r.part_number, r.diagram_reference, r.assembly_number, r.assembly_name)
                          for r in chosen),
            turn=state.turn, reasons=(), reply_id=rid)
        return ChatReply(kind=CLARIFY, reply_id=rid, options=labels, choices=True,
                         text="This part is in several assemblies.\nWhich diagram do you want to see?")
    views, missing = diagram_views(records)
    extra = len(views) - MAX_DIAGRAMS
    views = views[:MAX_DIAGRAMS]
    if not views:
        names = ", ".join(sorted({f"{r.part_number} ({r.assembly_name})" for r in missing}))
        return _simple(state, CLARIFY, NO_DIAGRAM.format(what=names or "that part"))
    if len(views) == 1:
        v = views[0]
        text = f"Here is the original catalogue diagram for {v.assembly_name} ({v.pages_text})."
    else:
        text = f"Here are the original catalogue diagrams ({len(views)}) for the parts you asked about."
    if extra > 0:
        text += f" {extra} more are not shown; ask about a specific part to see its own."
    if missing:
        names = ", ".join(sorted({r.part_number for r in missing}))
        text += " " + NO_DIAGRAM.format(what=names)
    reply = _simple(state, DIAGRAM, text, diagrams=views, diagram_requested=True, cautions=[CALLOUT_NOTE])
    reply.records = []
    return reply


def _diagram_from_context(state: ConversationState, lookup: LookupFn | None, norm: str,
                          pending: Pending | None) -> ChatReply:
    if lookup is None:
        return _simple(state, CLARIFY, "Diagrams are not available right now.")
    refs: list[tuple[str, int]] = []
    if pending:
        options = pending.options
        picked = None
        numbers = [int(n) for n in re.findall(r"\b\d+\b", norm)]
        if len(options) == 1:
            picked = 0
        elif len(numbers) == 1 and 1 <= numbers[0] <= len(options):
            picked = numbers[0] - 1
        if picked is None:
            return _simple(state, CLARIFY, "Which one do you want the diagram for? Reply with its number "
                                           "from the list, for example \"show diagram for 2\".", choices=True)
        refs = [(options[picked].part_number, options[picked].assembly_number)]
    elif state.last_refs:
        refs = list(state.last_refs)
    else:
        return _simple(state, CLARIFY, "Which part or assembly do you want to see? Tell me its name or part "
                                       "number first, then ask for the diagram.")
    records: list[RetrievedPart] = []
    for pn, assembly in dict.fromkeys(refs):
        records.extend(r for r in lookup(pn) if not assembly or r.assembly_number == assembly)
    if not records:
        return _simple(state, CLARIFY, NO_DIAGRAM.format(what="that part"))
    return diagram_reply(state, records)


def handle_diagram_click(state: ConversationState, part_number: str, assembly_number: int,
                         lookup: LookupFn) -> ChatReply:
    """The 'View diagram' button on a part card: that exact record's picture, no search needed."""
    state.turn += 1
    state.history.append(Turn("user", f"Show the diagram for {part_number}"))
    records = [r for r in lookup(part_number) if r.assembly_number == assembly_number]
    state.focus, state.pending = part_number, None
    state.last_refs = tuple((r.part_number, r.assembly_number) for r in records[:1])
    reply = diagram_reply(state, records) if records else _simple(
        state, CLARIFY, NO_DIAGRAM.format(what=part_number))
    state.history.append(Turn("assistant", reply.text))
    return reply


def handle_message(
    state: ConversationState,
    text: str,
    ask: AskFn,
    analyze: AnalyzeFn,
    scope: str = "",
    lookup: LookupFn | None = None,
) -> ChatReply:
    """Process one customer message. Updates `state` only if the whole turn succeeds."""
    text = (text or "").strip()[:MAX_INPUT_CHARS]
    snapshot = (state.turn, state.focus, state.pending, state.next_reply_id, list(state.history),
                state.last_refs)
    state.turn += 1
    state.history.append(Turn("user", text))
    try:
        reply = _handle(state, text, ask, analyze, scope, lookup)
    except Exception:
        state.turn, state.focus, state.pending, state.next_reply_id = snapshot[:4]
        state.history = deque(snapshot[4], maxlen=MAX_HISTORY)
        state.last_refs = snapshot[5]
        raise
    state.history.append(Turn("assistant", reply.text))
    return reply


def _handle(state: ConversationState, text: str, ask: AskFn, analyze: AnalyzeFn, scope: str,
            lookup: LookupFn | None = None) -> ChatReply:
    norm = normalize_phrase(text)
    if not norm:
        return _simple(state, CLARIFY, "Please type the name or part number of the spare part you need.")

    where = f" ({scope})" if scope else ""
    if _RESET.fullmatch(norm):
        state.focus, state.pending, state.last_refs = None, None, ()
        return _simple(state, SMALLTALK, "Okay, starting fresh. What spare part are you looking for?")

    pending = _active_pending(state)
    if wants_diagram(norm) and not (pending and _DIAGRAM_REF.search(norm)):
        stripped = " ".join(_REQUEST_FILLER.sub(" ", norm).split())
        analysis = analyze(stripped) if stripped and not _LOCATE.search(norm) else None
        has_signal = analysis is not None and (bool(analysis.part_number_candidates) or any(
            t not in _FOLLOWUP_FILLER for t in analysis.search_terms))
        if not has_signal:
            return _diagram_from_context(state, lookup, norm, pending)
        answer = ask(stripped)
        reply = _from_answer(state, answer)
        if reply.kind == ANSWER and len({r.assembly_number for r in reply.records}) > 1:
            return diagram_reply(state, reply.records)  # shared part: ask which assembly
        if reply.kind == ANSWER and reply.records:
            views, missing = diagram_views(reply.records)
            reply.diagrams = views[:MAX_DIAGRAMS]
            reply.diagram_requested = True
            if reply.diagrams:
                reply.cautions.append(CALLOUT_NOTE)
            if missing:
                reply.cautions.append(NO_DIAGRAM.format(
                    what=", ".join(sorted({r.part_number for r in missing}))))
        elif reply.records:
            reply.cautions.append("Choose or confirm one part first, then ask for its diagram.")
        return reply

    if pending:
        # A number/ordinal is checked first so "yes the first one" and "no 2" select, not answer yes/no.
        choice = _select(norm, pending.options)
        if choice == "invalid":
            return _simple(state, CLARIFY, f"Please choose a number between 1 and {len(pending.options)}, "
                                           "or describe the part differently.", choices=True)
        if isinstance(choice, int) and pending.kind == ASSEMBLY_CHOICE:
            state.pending = None
            name = pending.options[choice].label
            return _from_answer(state, ask(f"show all parts of the {name}"))
        if isinstance(choice, int) and pending.kind == DIAGRAM_CHOICE:
            state.pending = None
            option = pending.options[choice]
            rows = [r for r in (lookup(option.part_number) if lookup else [])
                    if r.assembly_number == option.assembly_number]
            state.focus, state.last_refs = option.part_number, ((option.part_number, option.assembly_number),)
            return diagram_reply(state, rows) if rows else _simple(
                state, CLARIFY, NO_DIAGRAM.format(what=option.part_number))
        if isinstance(choice, int):
            return _details(state, ask, pending.options[choice], pending, confirmed_by_customer=False)
        if _is_no(norm):
            state.pending = None
            return _simple(state, CLARIFY, "No problem. Could you describe the part differently, "
                                           "or give me its part number?")
        if _is_yes(norm):
            if len(pending.options) == 1:
                return _details(state, ask, pending.options[0], pending, confirmed_by_customer=True)
            return _simple(state, CLARIFY, "Which one do you mean? Reply with its number from the list.",
                           choices=True)

    if _GREETING.fullmatch(norm):
        return _simple(state, SMALLTALK, f"Hello! I can look up spare parts in the catalogue I have{where}. "
                                         "Ask for a part by name or part number, for example "
                                         "\"What is the front axle part number?\"")
    if _THANKS.fullmatch(norm):
        return _simple(state, SMALLTALK, "You're welcome! Ask me about another part any time.")
    if _BYE.fullmatch(norm):
        return _simple(state, SMALLTALK, "Goodbye! Use New conversation to start again whenever you like.")
    if not pending:
        if _is_yes(norm) or _is_no(norm):
            return _simple(state, CLARIFY, "I'm not sure what you're confirming. What spare part are you "
                                           "looking for? You can give a name or a part number.")
        picked = _parse_selection(norm)
        if picked is not None and (len(norm.split()) > 1 or norm.isdigit()):
            return _simple(state, CLARIFY, "There is nothing to choose from right now. What spare part "
                                           "are you looking for? You can give a name or a part number.")
    if _HELP.fullmatch(norm):
        return _simple(state, SMALLTALK,
                       f"I can find spare parts in the catalogue I have{where}. Ask by name (\"front wheel "
                       "bearing\") or part number. Then you can ask follow-ups such as quantity, page, "
                       "part number or diagram reference. If several parts match I will list them with "
                       "numbers; if I am unsure I will ask \"Did you mean...?\". I cannot give prices, stock "
                       "or compatibility information.")

    analysis = analyze(text)
    own_signal = bool(analysis.part_number_candidates) or analysis.other_model is not None or any(
        t not in _FOLLOWUP_FILLER for t in analysis.search_terms)
    attrs = _attributes(norm)

    if not own_signal:
        if attrs:
            if pending:
                return _simple(state, CLARIFY, "Which one do you mean? Reply with its number from the list.",
                               choices=True)
            if state.focus:
                pn = state.focus
                answer = ask(_ATTRIBUTE_QUERY[attrs[0]].format(pn=pn))
                reply = _from_answer(state, answer, assumed=pn, attrs=attrs)
                reply.compact = len(reply.records) == 1 and reply.kind == ANSWER  # concise: no full card
                if reply.compact:
                    reply.text = ""  # the compact fact line is the whole answer
                return reply
            return _simple(state, CLARIFY, "Which part do you mean? Tell me its name or part number first.")
        if pending:
            return _simple(state, CLARIFY, "Please reply with a number from the list, or describe the "
                                           "part you need.", choices=True)
        # Nothing to search for and nothing to follow up on: the normal pipeline asks for clarification.
        answer = ask(text)
        keep_focus = state.focus
        reply = _from_answer(state, answer)
        state.focus = keep_focus
        return reply

    # A new question with its own part words: never carry over the previous part or list.
    answer = ask(text)
    return _from_answer(state, answer, attrs=attrs if attrs else None)
