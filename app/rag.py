"""RAG pipeline: question -> hybrid retrieval -> grounded answer.

A library entry point only (the terminal chatbot is Stage 5).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from app.config import LLM_MAX_TOKENS, LLM_MODEL, LLM_PROVIDER
from app.grounding import validate_answer
from app.llm_client import (
    AnswerContext,
    AnswerGenerator,
    CatalogueInfo,
    LLMError,
    TemplateAnswerer,
    assembly_choice_message,
    assembly_needed_message,
    build_generator,
    clarification_message,
    not_found_message,
    other_model_message,
)
from app.presenter import (
    Presentation,
    generator_text_fits,
    present_clarification,
    present_no_records,
    present_other_model,
    present_records,
)
from app.query_processor import QueryAnalysis, process_query
from app.synonyms import get_default_table
from app.retrieval import (
    OUTCOME_NONE,
    HybridRetriever,
    RetrievalResult,
    RetrievedPart,
)

logger = logging.getLogger(__name__)

QUARANTINE_FILE = Path(__file__).resolve().parent.parent / "data" / "catalogue" / "quarantine.json"
_quarantine_cache: dict[str, list[int]] | None = None


def quarantined_pages(candidates) -> list[int]:
    """PDF pages of a part number the catalogue prints with conflicting descriptions (never imported).
    Lets the assistant say "conflicting" instead of "not found". Empty when none of the candidates is one."""
    global _quarantine_cache
    if _quarantine_cache is None:
        _quarantine_cache = {}
        if QUARANTINE_FILE.exists():
            for row in json.loads(QUARANTINE_FILE.read_text(encoding="utf-8")):
                _quarantine_cache.setdefault(str(row["part_number"]).upper(), []).append(int(row["page"]))
    pages: set[int] = set()
    for candidate in candidates:
        pages.update(_quarantine_cache.get(str(candidate).upper(), []))
    return sorted(pages)


@dataclass
class RagAnswer:
    question: str
    text: str  # the only text a customer may see
    records: list[RetrievedPart]
    source: str  # template | anthropic | template_fallback | no_records | other_model | clarification
    analysis: QueryAnalysis
    retrieval: RetrievalResult | None = None
    problems: list[str] = field(default_factory=list)  # grounding problems found
    outcome: str = OUTCOME_NONE  # confident | ambiguous | suggestion | none
    # A rejected LLM answer, kept ONLY for local evaluation reports. Never show it to a
    # customer and never log it; `text` already holds the safe replacement.
    rejected_text: str | None = None
    # Short customer wording (presentation="cards" only), derived from validated results; `text`
    # stays the grounded answer. Empty for presentation="text".
    display: str = ""
    bullets: list[str] = field(default_factory=list)
    display_source: str = "presenter"  # "presenter" (deterministic) | "generator" (its own short text)


class RagPipeline:
    def __init__(
        self,
        conn: psycopg.Connection,
        generator: AnswerGenerator | None = None,
        retriever: HybridRetriever | None = None,
    ) -> None:
        get_default_table()  # fail early if the approved synonym file is missing or inconsistent
        self.retriever = retriever or HybridRetriever(conn)
        self.vocabulary, self.context_words = self.retriever.catalogue_profile()
        self.generator = generator or build_generator(LLM_PROVIDER, LLM_MODEL, LLM_MAX_TOKENS)
        self._fallback = TemplateAnswerer()
        self.info = self._load_catalogue_info()

    def _load_catalogue_info(self) -> CatalogueInfo:
        rows = self.retriever.assembly_listing()
        if not rows:
            raise RuntimeError("The database has no assembly-part records. Run app.ingest first.")
        pages = [r.source_pdf_page for r in rows]
        first = rows[0]
        return CatalogueInfo(first.model_name, first.model_code, first.assembly_name,
                             first.assembly_number, min(pages), max(pages),
                             assembly_count=len({r.assembly_number for r in rows}), part_count=len(rows))

    def ask(self, question: str, presentation: str = "text") -> RagAnswer:
        """Answer one question. presentation="cards" asks for a short lead (the web
        interface shows the records itself); the default "text" is unchanged."""
        answer = self._ask(question, presentation)
        if presentation == "cards":
            pres = self._present(answer)
            answer.display, answer.bullets = pres.lead, pres.bullets
            if answer.source == "anthropic" and generator_text_fits(answer.text, answer.records, answer.outcome):
                # Claude's own validated wording is shown only when it already follows the short-answer
                # policy; otherwise the deterministic summary replaces it (the grounded text is kept).
                answer.display, answer.display_source = answer.text, "generator"
        return answer

    def _present(self, answer: RagAnswer) -> Presentation:
        retrieval, analysis = answer.retrieval, answer.analysis
        if answer.source == "other_model":
            return present_other_model(self.info, analysis.other_model)
        if answer.source == "clarification":
            return present_clarification(retrieval.assembly_choices if retrieval else None,
                                         bool(retrieval and "assembly_needed" in retrieval.reasons))
        if answer.records:
            return present_records(answer.records, retrieval, analysis)
        pages = quarantined_pages(analysis.part_number_candidates)
        if pages:
            return Presentation("I can't confirm that part number.", [
                f"The catalogue lists it on PDF pages {', '.join(map(str, pages))} with different descriptions.",
                "Please check it against your printed catalogue."])
        return present_no_records(analysis, retrieval)

    def _ask(self, question: str, presentation: str) -> RagAnswer:
        analysis = process_query(question, self.vocabulary, self.context_words)

        if analysis.other_model:
            text = other_model_message(self.info, analysis.other_model)
            return RagAnswer(question, text, [], "other_model", analysis)

        if not analysis.has_search_signal:
            return RagAnswer(question, clarification_message(self.info), [], "clarification", analysis)

        retrieval = self.retriever.search(analysis)
        if not retrieval.results:
            if retrieval.assembly_choices:
                return RagAnswer(question, assembly_choice_message(retrieval.assembly_choices), [],
                                 "clarification", analysis, retrieval)
            if "assembly_needed" in retrieval.reasons:
                return RagAnswer(question, assembly_needed_message(self.info), [], "clarification",
                                 analysis, retrieval)
            text = not_found_message(self.info, analysis.intents, retrieval.unmatched_terms,
                                     retrieval.conflicts)
            if quarantined_pages(analysis.part_number_candidates):
                text += (" That part number appears in the catalogue with conflicting descriptions, "
                         "so I did not use it.")
            return RagAnswer(question, text, [], "no_records", analysis, retrieval)

        ctx = AnswerContext(
            question=question,
            records=retrieval.results,
            status=retrieval.status,
            intents=analysis.intents,
            unmatched_terms=retrieval.unmatched_terms,
            outcome=retrieval.outcome,
            reasons=retrieval.reasons,
            unsupported_qualifiers=retrieval.unsupported_qualifiers,
            notes=retrieval.notes,
            presentation=presentation,
            total_candidates=retrieval.total_candidates,
        )
        # Numbers the system itself reports (e.g. the match count) may be repeated by the answer.
        system_text = " ".join(retrieval.reasons) + f" {retrieval.total_candidates}"
        source = self.generator.name
        raw_text = ""
        try:
            raw_text = self.generator.generate(ctx)
            problems = validate_answer(raw_text, ctx.records, ctx.intents, system_text)
        except LLMError as exc:
            logger.warning("LLM unavailable, using template answer: %s", exc)
            raw_text, problems = "", [str(exc)]

        if problems and self.generator.name != "template":
            # Log the problems only, never the rejected text.
            logger.warning("Rejected generated answer: %s", "; ".join(problems))
            text = self._fallback.generate(ctx)
            return RagAnswer(question, text, ctx.records, "template_fallback", analysis, retrieval,
                             problems, retrieval.outcome, rejected_text=raw_text or None)
        return RagAnswer(question, raw_text, ctx.records, source, analysis, retrieval, problems,
                         retrieval.outcome)
