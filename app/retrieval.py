"""Hybrid retrieval over PostgreSQL: exact, keyword (FTS + pg_trgm), semantic.

All catalogue facts come from SQL joins. Vectors are only used to find or order rows.

Evidence and priority (deterministic, interpretable; best evidence wins):
    1. exact part number              (highest priority, never overridden)
    2. exact description
    3. keyword evidence               PostgreSQL full-text + token match, plus guarded
                                      pg_trgm typo matching, ranked by term rarity
    4. near part number               suggestion only ("Did you mean ...?")
    5. semantic similarity            tie-break / debugging; optionally suggestion-only

Every result set carries an outcome:
    confident   one record, strong evidence
    ambiguous   several valid records tie: the customer is asked to choose
    suggestion  labelled "Did you mean?" (typo, unmatched qualifier, near part number)
    none        nothing found, or every candidate contradicted a modifier
A contradicting modifier (rear vs front, external vs internal ...) removes a
candidate, so it can never become a confident match.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import psycopg
from pgvector import Vector

from typing import Any

from app import config
from app.bm25 import BM25Index, rrf
from app.config import EMBEDDING_DIMENSIONS
from app.embeddings import embed_query
from app.query_processor import (
    ALL_MODIFIERS,
    LISTING,
    QueryAnalysis,
    modifier_conflicts,
    normalize_part_number,
    normalize_phrase,
    unspecified_qualifiers,
)
from app.text_matching import max_word_edits, near_part_numbers, osa_distance

TIER_EXACT_PART_NUMBER = "exact_part_number"
TIER_EXACT_DESCRIPTION = "exact_description"
TIER_ASSEMBLY_LISTING = "assembly_listing"
TIER_KEYWORD = "keyword"
TIER_NEAR_PART_NUMBER = "near_part_number"
TIER_SEMANTIC = "semantic"
_TIER_ORDER = {
    TIER_EXACT_PART_NUMBER: 0,
    TIER_EXACT_DESCRIPTION: 1,
    TIER_ASSEMBLY_LISTING: 2,
    TIER_KEYWORD: 3,
    TIER_NEAR_PART_NUMBER: 4,
    TIER_SEMANTIC: 5,
}

OUTCOME_CONFIDENT = "confident"
OUTCOME_AMBIGUOUS = "ambiguous"
OUTCOME_SUGGESTION = "suggestion"
OUTCOME_NONE = "none"

# pg_trgm word_similarity for typo tolerance. A trigram hit only counts when the
# word is ALSO within the allowed edit distance of a description word, which
# removes false matches such as "sprocket" ~ "SOCKET".
TRGM_THRESHOLD = 0.7
TRGM_WEIGHT = 0.6
SEMANTIC_TOP_K = 3

# Assembly numbers retrieval is limited to unless a retriever is given an explicit scope
# (None = the whole catalogue; set RETRIEVAL_SCOPE=28 in .env to work on the verified assembly only).
DEFAULT_SCOPE: tuple[int, ...] | None = config.RETRIEVAL_SCOPE
_USE_DEFAULT_SCOPE: Any = object()

# Hybrid (parent-child) retrieval settings. Chosen by design, then checked on the dev split only.
RRF_K = 60  # standard Reciprocal Rank Fusion constant
PARENT_FACTOR = 0.5  # a word found only in the assembly (parent) name counts half a word found in the description
PARENT_BM25_WEIGHT = 0.5  # weight of the assembly-name BM25 score added to the description BM25 score
MAX_RESULTS = 12  # records shown for an ambiguous list / suggestion (the rest are counted, not shown)
MAX_ASSEMBLY_CHOICES = 8  # more tied assemblies than this: ask for an assembly name instead of listing them

# Semantic variants: "raw" = original question, plain cosine (Stage 4);
# "centered" = cleaned query, cosine after removing the shared corpus mean.
SEMANTIC_VARIANTS = ("raw", "centered")

_BASE_COLUMNS = """ap.id, vm.model_name, vm.model_code, a.assembly_name, a.section_number,
       sp.part_number, sp.part_number_search, sp.description,
       ap.quantity, ap.diagram_callout_number, ap.source_pdf_page, ap.serial_number"""
_BASE_FROM = """FROM assembly_parts ap
JOIN spare_parts sp ON sp.id = ap.spare_part_id
JOIN assemblies a ON a.id = ap.assembly_id
JOIN vehicle_models vm ON vm.id = a.model_id"""
_BASE_SELECT = f"SELECT {_BASE_COLUMNS}\n{_BASE_FROM}\n"

# Terms are sanitized to [a-z0-9]+ by the caller, so to_tsquery is safe.
_KEYWORD_SQL = f"""
SELECT {_BASE_COLUMNS},
       t.term,
       to_tsvector('simple', sp.description) @@ to_tsquery('simple', t.term) AS d_fts,
       string_to_array(trim(regexp_replace(lower(sp.description), '[^a-z0-9]+', ' ', 'g')), ' ')
           @> ARRAY[t.term] AS d_tok,
       word_similarity(t.term, sp.description) AS d_sim,
       to_tsvector('simple', a.assembly_name || ' ' || vm.model_name)
           @@ to_tsquery('simple', t.term) AS m_fts
{_BASE_FROM}
CROSS JOIN unnest(%s::text[]) AS t(term)
"""


@dataclass
class RetrievedPart:
    """One assembly-part record, with every field read from PostgreSQL."""

    assembly_part_id: int
    model_name: str
    model_code: str
    assembly_name: str
    assembly_number: int
    part_number: str
    part_number_search: str
    description: str
    quantity: int
    diagram_reference: int
    source_pdf_page: int
    serial_number: int
    tier: str = ""
    match_detail: str = ""
    keyword_score: tuple[float, float, float] = (0.0, 0.0, 0.0)
    similarity: float | None = None


@dataclass
class KeywordHit:
    parts: list[RetrievedPart]  # the best-evidence group, ordered
    matched: set[str]
    unmatched_context: list[str]  # assembly/model words found in neither description nor assembly name


@dataclass
class RetrievalResult:
    analysis: QueryAnalysis
    results: list[RetrievedPart]
    status: str  # tier that produced the records, or "none"
    unmatched_terms: list[str] = field(default_factory=list)
    semantic_candidates: list[tuple[str, float]] = field(default_factory=list)
    outcome: str = OUTCOME_NONE
    reasons: list[str] = field(default_factory=list)  # why a suggestion / why rejected
    conflicts: list[tuple[str, str]] = field(default_factory=list)  # (asked, catalogue says)
    # (qualifier asked for, "left/right"): the catalogue states nothing for that qualifier
    unsupported_qualifiers: list[tuple[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # equivalent-synonym matches to mention
    total_candidates: int = 0  # matches before the display cap (len(results) <= MAX_RESULTS)
    assembly_choices: list[tuple[int, str]] = field(default_factory=list)  # (number, name) to choose from


def _row_to_part(row: tuple, tier: str = "", detail: str = "") -> RetrievedPart:
    return RetrievedPart(
        assembly_part_id=row[0], model_name=row[1], model_code=row[2],
        assembly_name=row[3], assembly_number=row[4], part_number=row[5],
        part_number_search=row[6], description=row[7], quantity=row[8],
        diagram_reference=row[9], source_pdf_page=row[10], serial_number=row[11],
        tier=tier, match_detail=detail,
    )


class HybridRetriever:
    def __init__(
        self,
        conn: psycopg.Connection,
        semantic_variant: str = "raw",
        semantic_accept_gap: float | None = None,
        assembly_scope: Any = _USE_DEFAULT_SCOPE,
        mode: str = "hybrid",
        ranking: str = "rrf",
        rrf_k: int = RRF_K,
    ) -> None:
        """semantic_variant: how similarity is computed and attached ("raw"/"centered").
        semantic_accept_gap: if set, a semantic-only result whose top-1 beats top-2 by
        at least this gap may be offered as a labelled suggestion. None (default)
        means weak semantic evidence alone always returns "not found".
        assembly_scope: restrict every query to these assembly numbers (None = the whole
        catalogue). mode: "hybrid" (parent-child scoring, BM25 + RRF ordering) or "legacy"
        (the Stage 4.5 logic, kept for comparison). ranking: how candidates inside the same
        evidence group are ordered: "rrf" | "bm25" | "semantic" | "serial"."""
        if semantic_variant not in SEMANTIC_VARIANTS:
            raise ValueError(f"semantic_variant must be one of {SEMANTIC_VARIANTS}")
        if mode not in ("hybrid", "legacy") or ranking not in ("rrf", "bm25", "semantic", "serial"):
            raise ValueError("mode must be hybrid|legacy and ranking rrf|bm25|semantic|serial")
        self.conn = conn
        self.semantic_variant = semantic_variant
        self.semantic_accept_gap = semantic_accept_gap
        chosen = DEFAULT_SCOPE if assembly_scope is _USE_DEFAULT_SCOPE else assembly_scope
        self.scope = tuple(chosen) if chosen else None
        self.mode, self.ranking, self.rrf_k = mode, ranking, rrf_k
        self._mean: np.ndarray | None = None
        self._stats_loaded = False
        self._desc_tokens: dict[int, set[str]] = {}
        self._labels: dict[int, str] = {}
        self._part_keys: list[str] = []
        self._weights: dict[str, float] = {}
        self._asm_of: dict[int, int] = {}  # assembly_part id -> assembly number
        self._asm_names: dict[int, str] = {}  # assembly number -> name
        self._asm_tokens: dict[int, list[str]] = {}
        self._bm25_child: BM25Index | None = None
        self._bm25_parent: BM25Index | None = None

    def _scope_sql(self, alias: str = "a", prefix: str = " AND ") -> tuple[str, tuple]:
        """SQL fragment limiting a query to the configured assemblies."""
        if self.scope is None:
            return "", ()
        return f"{prefix}{alias}.section_number = ANY(%s)", (list(self.scope),)

    # -- catalogue profile and statistics ------------------------------------------
    def catalogue_profile(self) -> tuple[frozenset[str], frozenset[str]]:
        """Return (description vocabulary, assembly/model context words)."""
        clause, params = self._scope_sql(prefix=" WHERE ")
        rows = self.conn.execute(
            "SELECT sp.description, a.assembly_name, vm.model_name "
            "FROM assembly_parts ap JOIN spare_parts sp ON sp.id = ap.spare_part_id "
            "JOIN assemblies a ON a.id = ap.assembly_id "
            "JOIN vehicle_models vm ON vm.id = a.model_id" + clause, params
        ).fetchall()
        vocab: set[str] = set()
        context: set[str] = set()
        for description, assembly_name, model_name in rows:
            vocab.update(normalize_phrase(description).split())
            context.update(normalize_phrase(assembly_name).split())
            context.update(normalize_phrase(model_name).split())
        context = {w for w in context if len(w) > 2 and not w.isdigit()}
        vocab.update(context)
        if self.mode == "hybrid":
            # Side/position words (lh, rh, internal, inner ...) describe WHERE a part is; they are matched
            # in the description or the assembly name and policed by the modifier rules, so they are not
            # required description words.
            context |= ALL_MODIFIERS & vocab
        return frozenset(vocab), frozenset(context)

    def _load_stats(self) -> None:
        if self._stats_loaded:
            return
        clause, params = self._scope_sql(prefix=" WHERE ")
        rows = self.conn.execute(
            "SELECT ap.id, sp.part_number, sp.part_number_search, sp.description, a.section_number, a.assembly_name "
            "FROM assembly_parts ap JOIN spare_parts sp ON sp.id = ap.spare_part_id "
            "JOIN assemblies a ON a.id = ap.assembly_id" + clause, params
        ).fetchall()
        document_frequency: Counter[str] = Counter()
        child_docs: dict[int, list[str]] = {}
        for apid, part_number, key, description, asm_no, asm_name in rows:
            words = normalize_phrase(description).split()
            tokens = set(words)
            self._desc_tokens[apid] = tokens
            self._labels[apid] = f"{part_number} {description}"
            if key not in self._part_keys:
                self._part_keys.append(key)
            document_frequency.update(tokens)
            child_docs[apid] = words
            self._asm_of[apid] = asm_no
            if asm_no not in self._asm_names:
                self._asm_names[asm_no] = asm_name
                self._asm_tokens[asm_no] = normalize_phrase(asm_name).split()
        total = max(len(rows), 1)
        # Rarer words are stronger evidence than words shared by many records.
        self._weights = {t: math.log(1 + total / df) for t, df in document_frequency.items()}
        # BM25 indexes over verified PostgreSQL text: child = part description, parent = assembly name.
        self._bm25_child = BM25Index(child_docs)
        self._bm25_parent = BM25Index({n: toks for n, toks in self._asm_tokens.items()})
        self._stats_loaded = True

    def part_number_keys(self) -> list[str]:
        self._load_stats()
        return list(self._part_keys)

    # -- individual strategies -----------------------------------------------------------
    def exact_part_number(self, candidates: tuple[str, ...]) -> list[RetrievedPart]:
        keys = sorted({normalize_part_number(c) for c in candidates})
        if not keys:
            return []
        clause, params = self._scope_sql()
        rows = self.conn.execute(
            _BASE_SELECT + " WHERE sp.part_number_search = ANY(%s)" + clause
            + " ORDER BY a.section_number, ap.serial_number",
            (keys, *params),
        ).fetchall()
        return [_row_to_part(r, TIER_EXACT_PART_NUMBER, "part number match") for r in rows]

    def exact_description(self, phrases: tuple[str, ...]) -> list[RetrievedPart]:
        if not phrases:
            return []
        clause, params = self._scope_sql()
        rows = self.conn.execute(
            _BASE_SELECT
            + " WHERE trim(regexp_replace(lower(sp.description), '[^a-z0-9]+', ' ', 'g')) = ANY(%s)" + clause
            + " ORDER BY a.section_number, ap.serial_number",
            (list(phrases), *params),
        ).fetchall()
        return [_row_to_part(r, TIER_EXACT_DESCRIPTION, "description match") for r in rows]

    def assembly_listing(self, assembly_number: int | None = None) -> list[RetrievedPart]:
        """Every record in scope (or in one assembly), in catalogue order."""
        clause, params = self._scope_sql(prefix=" WHERE ")
        if assembly_number is not None:
            clause = (clause + " AND " if clause else " WHERE ") + "a.section_number = %s"
            params = (*params, assembly_number)
        rows = self.conn.execute(_BASE_SELECT + clause + " ORDER BY a.section_number, ap.serial_number",
                                 params).fetchall()
        return [_row_to_part(r, TIER_ASSEMBLY_LISTING, "assembly listing") for r in rows]

    def near_part_number(self, analysis: QueryAnalysis) -> tuple[list[RetrievedPart], list[str]]:
        """Records whose part number is one edit away from a typed part number."""
        self._load_stats()
        keys: list[str] = []
        reasons: list[str] = []
        for candidate in analysis.part_number_candidates:
            for key in near_part_numbers(candidate, self._part_keys):
                if key not in keys:
                    keys.append(key)
                    reasons.append(f"'{candidate}' is not a catalogue part number; it is close to {key}")
        if not keys:
            return [], []
        clause, params = self._scope_sql()
        rows = self.conn.execute(
            _BASE_SELECT + " WHERE sp.part_number_search = ANY(%s)" + clause
            + " ORDER BY a.section_number, ap.serial_number", (keys, *params)
        ).fetchall()
        return [_row_to_part(r, TIER_NEAR_PART_NUMBER, "close to the typed part number") for r in rows], reasons

    def keyword(self, analysis: QueryAnalysis) -> tuple[list[RetrievedPart], set[str]]:
        """Keyword evidence for the configured mode: (best-evidence records, terms that matched)."""
        if self.mode == "legacy":
            return self._keyword_legacy(analysis)
        hit = self.keyword_hybrid(analysis)
        return hit.parts, hit.matched

    def keyword_hybrid(self, analysis: QueryAnalysis, sem_scores: dict[int, float] | None = None) -> KeywordHit:
        """Parent-child keyword evidence.

        A term counts as matched if it is in the part's DESCRIPTION (child; full weight, typo-tolerant
        through guarded pg_trgm) or, for assembly-name words, in the part's ASSEMBLY name (parent; half
        weight). Specific words must match a description. Candidates are grouped by how much evidence
        they have; only the best group is returned, ordered by BM25 + semantic RRF. The ordering never
        changes which records are in the group, so it cannot make an uncertain match confident.
        """
        self._load_stats()
        terms = [t for t in analysis.search_terms if t.isalnum()]
        if not terms:
            return KeywordHit([], set(), [])
        clause, params = self._scope_sql(prefix=" WHERE ")
        rows = self.conn.execute(_KEYWORD_SQL + clause, (terms, *params)).fetchall()
        content = set(analysis.content_terms)
        per_part: dict[int, dict] = {}
        for row in rows:
            part_row, (term, d_fts, d_tok, d_sim, m_fts) = row[:12], row[12:]
            entry = per_part.setdefault(part_row[0], {"row": part_row, "content": {}, "context": {}})
            strength = 0.0
            if d_fts or d_tok:
                strength = 1.0
            elif len(term) >= 5 and d_sim >= TRGM_THRESHOLD and self._within_edits(
                    term, self._desc_tokens.get(part_row[0], set())):
                strength = TRGM_WEIGHT
            weight = self._weights.get(term, 1.0)
            if term in content:
                if strength:
                    entry["content"][term] = weight * strength
            elif strength:
                entry["context"][term] = weight * strength
            elif m_fts:  # an assembly-name word found only in the parent
                entry["context"][term] = weight * PARENT_FACTOR
        scored = []
        for entry in per_part.values():
            if content and not entry["content"]:
                continue
            if not content and not entry["context"]:
                continue
            key = (round(sum(entry["content"].values()), 6), round(sum(entry["context"].values()), 6))
            scored.append((key, entry))
        if not scored:
            return KeywordHit([], set(), [])
        best = max(k for k, _ in scored)
        parts: list[RetrievedPart] = []
        matched: set[str] = set()
        for key, entry in scored:
            if key != best:
                continue
            hit_terms = sorted(set(entry["content"]) | set(entry["context"]))
            matched.update(hit_terms)
            part = _row_to_part(entry["row"], TIER_KEYWORD, "keyword match: " + ", ".join(hit_terms))
            part.keyword_score = (key[0], key[1], 0.0)
            parts.append(part)
        parts = self._order(parts, analysis, sem_scores)
        unmatched_context = [t for t in analysis.context_terms if t not in matched]
        return KeywordHit(parts, matched, unmatched_context)

    def _order(self, parts: list[RetrievedPart], analysis: QueryAnalysis,
               sem_scores: dict[int, float] | None) -> list[RetrievedPart]:
        """Order candidates of equal evidence: BM25 (description + assembly name) fused with semantic
        similarity by Reciprocal Rank Fusion. Ordering only: membership is decided by evidence."""
        by_catalogue = sorted(parts, key=lambda p: (p.assembly_number, p.serial_number))
        if self.ranking == "serial" or len(parts) < 2:
            return by_catalogue
        terms = [t for t in analysis.search_terms if t.isalnum()]
        ids = [p.assembly_part_id for p in by_catalogue]
        child = self._bm25_child.scores(terms, ids) if self._bm25_child else {}
        parent = self._bm25_parent.scores(terms, {self._asm_of.get(i, 0) for i in ids}) if self._bm25_parent else {}
        bm25 = {i: child.get(i, 0.0) + PARENT_BM25_WEIGHT * parent.get(self._asm_of.get(i, 0), 0.0) for i in ids}
        bm25_rank = sorted(ids, key=lambda i: -bm25[i])
        sem = sem_scores or {}
        sem_rank = sorted(ids, key=lambda i: -sem.get(i, -1.0))
        if self.ranking == "bm25":
            order = {i: 1.0 / (r + 1) for r, i in enumerate(bm25_rank)}
        elif self.ranking == "semantic":
            order = {i: 1.0 / (r + 1) for r, i in enumerate(sem_rank)}
        else:
            order = rrf([bm25_rank, sem_rank], self.rrf_k)
        index = {p.assembly_part_id: n for n, p in enumerate(by_catalogue)}
        return sorted(parts, key=lambda p: (-order.get(p.assembly_part_id, 0.0), index[p.assembly_part_id]))

    def _keyword_legacy(self, analysis: QueryAnalysis) -> tuple[list[RetrievedPart], set[str]]:
        """Full-text/token match per term, plus guarded pg_trgm typo matching (Stage 4.5 logic).

        Specific (content) terms drive the ranking, weighted by how rare the word is;
        assembly/model words only break ties because every record shares them. If the
        query has specific terms and none match, nothing is returned (no fallback to
        shared words). Returns (best-scoring records, terms that matched any of them).
        """
        self._load_stats()
        terms = [t for t in analysis.search_terms if t.isalnum()]
        if not terms:
            return [], set()
        clause, params = self._scope_sql(prefix=" WHERE ")
        rows = self.conn.execute(_KEYWORD_SQL + clause, (terms, *params)).fetchall()

        content = set(analysis.content_terms)
        per_part: dict[int, dict] = {}
        for row in rows:
            part_row, (term, d_fts, d_tok, d_sim, m_fts) = row[:12], row[12:]
            entry = per_part.setdefault(
                part_row[0], {"row": part_row, "content": {}, "context": {}, "model": set()}
            )
            strength = 0.0
            if d_fts or d_tok:
                strength = 1.0
            elif len(term) >= 5 and d_sim >= TRGM_THRESHOLD and self._within_edits(
                term, self._desc_tokens.get(part_row[0], set())
            ):
                strength = TRGM_WEIGHT
            if strength:
                weight = self._weights.get(term, 1.0) * strength
                entry["content" if term in content else "context"][term] = weight
            if m_fts:
                entry["model"].add(term)

        scored = []
        for entry in per_part.values():
            score = (round(sum(entry["content"].values()), 6),
                     round(sum(entry["context"].values()), 6), float(len(entry["model"])))
            if content and not entry["content"]:
                continue  # specific words given, none matched: not a keyword hit
            if not content and not entry["context"]:
                continue
            scored.append((score, entry))
        if not scored:
            return [], set()

        best = max(s for s, _ in scored)
        parts: list[RetrievedPart] = []
        matched: set[str] = set()
        for score, entry in scored:
            if score != best:
                continue
            terms_hit = sorted(set(entry["content"]) | set(entry["context"]))
            matched.update(terms_hit)
            part = _row_to_part(entry["row"], TIER_KEYWORD, "keyword match: " + ", ".join(terms_hit))
            part.keyword_score = score
            parts.append(part)
        parts.sort(key=lambda p: p.serial_number)
        return parts, matched

    @staticmethod
    def _within_edits(term: str, words: set[str]) -> bool:
        allowed = max_word_edits(len(term))
        return allowed > 0 and any(
            w[0] == term[0] and abs(len(w) - len(term)) <= allowed and osa_distance(term, w) <= allowed
            for w in words if w
        )

    # -- semantic ---------------------------------------------------------------------------
    def corpus_mean(self) -> np.ndarray:
        """Mean of the stored embeddings (computed by PostgreSQL), cached."""
        if self._mean is None:
            clause, params = self._scope_sql(prefix=" WHERE ")
            row = self.conn.execute(
                "SELECT avg(pe.embedding) FROM part_embeddings pe JOIN assembly_parts ap ON ap.id = pe.assembly_part_id "
                "JOIN assemblies a ON a.id = ap.assembly_id" + clause, params).fetchone()
            self._mean = np.asarray(row[0].to_numpy(), dtype="float32")
        return self._mean

    def semantic_scores(self, query_text: str, centered: bool = False) -> dict[int, float]:
        """Cosine similarity of the query to every stored assembly-part embedding.

        centered=True subtracts the corpus mean from both sides first (removes the
        boilerplate shared by all stored texts), computed in PostgreSQL."""
        query = np.asarray(embed_query(query_text), dtype="float32")
        assert query.shape == (EMBEDDING_DIMENSIONS,)
        clause, params = self._scope_sql(prefix=" WHERE ")
        join = ("FROM part_embeddings pe JOIN assembly_parts ap ON ap.id = pe.assembly_part_id "
                "JOIN assemblies a ON a.id = ap.assembly_id")
        if not centered:
            rows = self.conn.execute(
                f"SELECT pe.assembly_part_id, 1 - (pe.embedding <=> %s) {join}{clause}",
                (Vector(query), *params),
            ).fetchall()
        else:
            mean = self.corpus_mean()
            shifted = query - mean
            if not np.linalg.norm(shifted):
                return {}
            rows = self.conn.execute(
                f"SELECT pe.assembly_part_id, 1 - ((pe.embedding - %s::vector) <=> %s::vector) {join}{clause}",
                (Vector(mean), Vector(shifted), *params),
            ).fetchall()
        return {r[0]: float(r[1]) for r in rows}

    def semantic_text(self, analysis: QueryAnalysis) -> str:
        """Text embedded for the configured variant."""
        if self.semantic_variant == "centered":
            return " ".join(analysis.search_terms) or analysis.original
        return analysis.original

    # -- parent (assembly) retrieval ---------------------------------------------------------------
    def assembly_candidates(self, analysis: QueryAnalysis) -> list[tuple[int, str]]:
        """Assemblies whose NAME best matches the question (ties kept; fewer extra name words win)."""
        self._load_stats()
        terms = [t for t in analysis.search_terms if t != "assembly"]
        if not terms or self._bm25_parent is None:
            return []
        scored: list[tuple[tuple[float, int], int]] = []
        for number, tokens in self._asm_tokens.items():
            name_words = set(tokens)
            matched = [t for t in terms if t in name_words]
            if not matched:
                continue
            weight = round(sum(self._bm25_parent.idf(t) for t in matched), 6)
            extra = len(name_words - set(terms) - {"assembly", "assy", "and", "the"})
            scored.append(((weight, -extra), number))
        if not scored:
            return []
        top = max(k for k, _ in scored)
        return [(n, self._asm_names[n]) for k, n in sorted(scored, key=lambda x: x[1]) if k == top]

    def _assembly_search(self, analysis: QueryAnalysis, finish: Any) -> RetrievalResult | None:
        """"Show all parts of the <assembly>": one assembly lists its parts, tied assemblies are
        offered as a choice. Returns None when no assembly is named (the caller falls through)."""
        candidates = self.assembly_candidates(analysis)
        if len(candidates) == 1:
            number = candidates[0][0]
            result = finish(self.assembly_listing(number), TIER_ASSEMBLY_LISTING, OUTCOME_CONFIDENT)
            result.reasons = [f"assembly {number}: {candidates[0][1]}"]
            return result
        if 2 <= len(candidates) <= MAX_ASSEMBLY_CHOICES:
            result = finish([], "none", OUTCOME_NONE)
            result.assembly_choices = candidates
            return result
        if LISTING in analysis.intents:
            if self.scope is not None and len(self._asm_names) == 1:
                return finish(self.assembly_listing(), TIER_ASSEMBLY_LISTING, OUTCOME_CONFIDENT)
            result = finish([], "none", OUTCOME_NONE)
            result.reasons = ["assembly_needed"]
            return result
        return None

    # -- conflicts ----------------------------------------------------------------------------
    @staticmethod
    def _qualifier_support(parts: list[RetrievedPart], analysis: QueryAnalysis
                           ) -> tuple[list[RetrievedPart], list[tuple[str, str]]]:
        """Handle qualifiers the question asks for but the records do not state.

        If some candidates state the qualifier, keep only those. If none does, keep
        them all but report the qualifiers so the answer can say the catalogue gives
        no such information (the part is then never a confident match)."""
        if not analysis.modifiers:
            return parts, []
        supported: list[RetrievedPart] = []
        missing: dict[str, str] = {}
        for part in parts:
            found = unspecified_qualifiers(
                analysis.normalized, f"{part.description} {part.assembly_name} {part.model_name}")
            if found:
                missing.update(found)
            else:
                supported.append(part)
        if supported:
            return supported, []
        return parts, sorted(missing.items())

    @staticmethod
    def _drop_conflicts(parts: list[RetrievedPart], analysis: QueryAnalysis
                        ) -> tuple[list[RetrievedPart], list[tuple[str, str]]]:
        if not analysis.modifiers:
            return parts, []
        kept: list[RetrievedPart] = []
        conflicts: set[tuple[str, str]] = set()
        for part in parts:
            found = modifier_conflicts(
                analysis.normalized, f"{part.description} {part.assembly_name} {part.model_name}")
            if found:
                conflicts.update(found)
            else:
                kept.append(part)
        return kept, sorted(conflicts)

    def _catalogue_conflicts(self, analysis: QueryAnalysis) -> list[tuple[str, str]]:
        """Modifier conflicts between the question and the catalogue as a whole."""
        if not analysis.modifiers:
            return []
        found: set[tuple[str, str]] = set()
        for part in self.assembly_listing():
            found.update(modifier_conflicts(
                analysis.normalized, f"{part.description} {part.assembly_name} {part.model_name}"))
        return sorted(found)

    # -- hybrid -------------------------------------------------------------------------------
    def search(self, analysis: QueryAnalysis) -> RetrievalResult:
        self._load_stats()
        centered = self.semantic_variant == "centered"
        scores = self.semantic_scores(self.semantic_text(analysis), centered=centered)
        ranked_semantic = sorted(scores.items(), key=lambda kv: -kv[1])

        def finish(parts: list[RetrievedPart], status: str, outcome: str,
                   unmatched: list[str] | None = None, reasons: list[str] | None = None,
                   conflicts: list[tuple[str, str]] | None = None) -> RetrievalResult:
            for p in parts:
                p.similarity = scores.get(p.assembly_part_id)
            if self.mode == "legacy":
                parts.sort(key=lambda p: (_TIER_ORDER[p.tier], p.serial_number))
            else:  # stable: keeps the BM25 + RRF order inside each tier
                parts.sort(key=lambda p: _TIER_ORDER[p.tier])
            if outcome == OUTCOME_NONE:
                parts, status = [], "none"
            total = len(parts)
            if self.mode == "hybrid" and outcome in (OUTCOME_AMBIGUOUS, OUTCOME_SUGGESTION) and total > MAX_RESULTS:
                parts = parts[:MAX_RESULTS]  # the rest are counted (total_candidates) but not listed
            candidates = [(self._labels[apid], round(sim, 4)) for apid, sim in ranked_semantic[:5]
                          if apid in self._labels]
            result = RetrievalResult(analysis, parts, status, unmatched or [], candidates,
                                     outcome, reasons or [], conflicts or [])
            result.total_candidates = total
            return result

        def with_modifier_check(parts: list[RetrievedPart], status: str, outcome_if_ok: str,
                                unmatched: list[str] | None = None, reasons: list[str] | None = None
                                ) -> RetrievalResult:
            kept, conflicts = self._drop_conflicts(parts, analysis)
            if not kept:
                return finish([], "none", OUTCOME_NONE, unmatched, reasons, conflicts)
            kept, unsupported = self._qualifier_support(kept, analysis)
            outcome = outcome_if_ok
            if self.mode == "legacy":
                if outcome == OUTCOME_CONFIDENT and len(kept) > 1:
                    outcome = OUTCOME_AMBIGUOUS
            elif (outcome == OUTCOME_CONFIDENT and status != TIER_EXACT_PART_NUMBER
                  and len({p.part_number_search for p in kept}) > 1):
                # Several DIFFERENT parts tie. The same part listed under several assemblies is ONE part
                # found in several places, so it stays confident and every assembly is shown.
                outcome = OUTCOME_AMBIGUOUS
            if unsupported:
                # Asked for a qualifier (e.g. "left") the catalogue says nothing about:
                # never confident. Replace the generic "no record contains 'left'" note.
                words = {w for w, _ in unsupported}
                unmatched = [t for t in (unmatched or []) if t not in words]
                reasons = [r for r in (reasons or []) if r not in {f"no record contains '{w}'" for w in words}]
                reasons += [f"the catalogue gives no {label} information for this part"
                            for _, label in unsupported]
                outcome = OUTCOME_SUGGESTION
            related = analysis.related_matches
            if related and status in (TIER_KEYWORD, TIER_EXACT_DESCRIPTION):
                # A related (not equivalent) term may only ever give a labelled suggestion,
                # even if the catalogue words also match natively (e.g. "tyre valve").
                outcome = OUTCOME_SUGGESTION
                reasons = list(reasons or []) + [
                    f"'{m.phrase}' is only a related term for '{' '.join(m.maps_to)}', not an equivalent"
                    for m in related]
            result = finish(kept, status, outcome, unmatched, reasons, conflicts)
            result.unsupported_qualifiers = unsupported
            result.notes = [f"matched '{m.phrase}' as the equivalent catalogue term '{' '.join(m.maps_to)}'"
                            for m in analysis.equivalent_matches if m.phrase != " ".join(m.maps_to)]
            return result

        # 1. exact part number: highest priority
        parts = self.exact_part_number(analysis.part_number_candidates)
        if parts:
            if self.mode == "legacy":
                distinct = len({p.part_number_search for p in parts}) == len(parts)
                return with_modifier_check(parts, TIER_EXACT_PART_NUMBER,
                                           OUTCOME_CONFIDENT if distinct else OUTCOME_AMBIGUOUS)
            # A part number identifies ONE part, even when the catalogue lists it in several
            # assemblies: every assembly row is returned with its own parent context.
            return with_modifier_check(parts, TIER_EXACT_PART_NUMBER, OUTCOME_CONFIDENT)

        # 2. exact description (+ other records sharing the words, so ambiguity is visible)
        parts = self.exact_description(analysis.phrases)
        if parts:
            seen = {p.assembly_part_id for p in parts}
            if self.mode == "hybrid":
                extra = self.keyword_hybrid(analysis, scores).parts
            else:
                extra, _ = self.keyword(analysis)
            parts += [p for p in extra if p.assembly_part_id not in seen]
            if analysis.typo_corrections:  # an exact match only after fixing a typo: never confident
                reasons = [f"I read '{k}' as '{v}'" for k, v in analysis.typo_corrections.items()]
                return with_modifier_check(parts, TIER_EXACT_DESCRIPTION, OUTCOME_SUGGESTION, [], reasons)
            return with_modifier_check(parts, TIER_EXACT_DESCRIPTION, OUTCOME_CONFIDENT)

        # 3. whole-assembly listing (parent retrieval)
        if self.mode == "legacy":
            if LISTING in analysis.intents and not analysis.content_terms:
                return finish(self.assembly_listing(), TIER_ASSEMBLY_LISTING, OUTCOME_CONFIDENT)
        else:
            wants_assembly = not analysis.content_terms and (
                LISTING in analysis.intents or "assembly" in analysis.search_terms)
            if wants_assembly:
                listed = self._assembly_search(analysis, finish)
                if listed is not None:
                    return listed

        # 4. keyword evidence
        if self.mode == "hybrid":
            hit = self.keyword_hybrid(analysis, scores)
            parts, matched = hit.parts, hit.matched
        else:
            parts, matched = self.keyword(analysis)
        if parts:
            unmatched = [t for t in analysis.content_terms if t not in matched]
            if self.mode == "hybrid":
                unmatched += [t for t in hit.unmatched_context if t not in unmatched]
            typo_used = {k: v for k, v in analysis.typo_corrections.items() if v in matched}
            if (self.mode == "hybrid" and unmatched and not typo_used and not analysis.related_matches
                    and len(unmatched) > len(matched)):
                # More of what was asked appears in no record than in any record ("fuel injector pump" matched only
                # "injector"): too little support even for a labelled suggestion.
                parts = []
        if parts:
            typo_used = {k: v for k, v in analysis.typo_corrections.items() if v in matched}
            reasons: list[str] = [f"I read '{k}' as '{v}'" for k, v in typo_used.items()]
            reasons += [f"no record contains '{t}'" for t in unmatched]
            outcome = OUTCOME_SUGGESTION if (typo_used or unmatched) else OUTCOME_CONFIDENT
            return with_modifier_check(parts, TIER_KEYWORD, outcome, unmatched, reasons)

        # 5. a typed part number that is one edit away from a real one: suggest only
        parts, reasons = self.near_part_number(analysis)
        if parts:
            return with_modifier_check(parts, TIER_NEAR_PART_NUMBER, OUTCOME_SUGGESTION, [], reasons)

        # 6. semantic-only evidence: "not found" unless explicitly enabled (see experiment)
        if (self.semantic_accept_gap is not None and analysis.has_search_signal
                and len(ranked_semantic) >= 2):
            (top_id, top), (_, second) = ranked_semantic[0], ranked_semantic[1]
            if top - second >= self.semantic_accept_gap:
                row = self.conn.execute(_BASE_SELECT + " WHERE ap.id = %s", (top_id,)).fetchone()
                part = _row_to_part(row, TIER_SEMANTIC, f"semantic similarity only ({top:.3f})")
                return with_modifier_check([part], TIER_SEMANTIC, OUTCOME_SUGGESTION,
                                           list(analysis.search_terms),
                                           ["the match is based on meaning only; no words matched"])

        unmatched = list(analysis.content_terms or analysis.context_terms)
        return finish([], "none", OUTCOME_NONE, unmatched, [], self._catalogue_conflicts(analysis))

