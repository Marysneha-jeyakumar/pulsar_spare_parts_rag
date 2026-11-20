"""Glue between the web interface, the conversation manager and the existing RAG pipeline.

No Streamlit here, so everything is testable without a browser.

  * One short-lived PostgreSQL connection and one RagPipeline per question (the embedding model
    itself is cached for the whole process in app.embeddings).
  * Offline answers by default. Claude is used only when the caller passes mode="anthropic", and
    then every attempt is counted against a per-session budget; at the limit answers are offline.
  * The existing grounding validator and offline fallback do the safety work (inside RagPipeline).
  * Rejected Claude text and credentials never reach a reply.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from app import config
from app.config import LLM_MAX_TOKENS, LLM_MODEL, MAX_LLM_CALLS_PER_SESSION
from app.conversation import (
    ERROR,
    ChatReply,
    ConversationState,
    handle_diagram_click,
    handle_message,
)
from app.db import DatabaseUnavailableError, connect
from app.llm_client import AnswerContext, AnswerGenerator, LLMError, TemplateAnswerer, build_generator
from app.query_processor import process_query
from app.rag import RagPipeline
from app.retrieval import HybridRetriever

logger = logging.getLogger(__name__)

MODE_OFFLINE = "offline"
MODE_ANTHROPIC = "anthropic"

MSG_DATABASE_DOWN = ("I can't reach the parts database right now. Please make sure it is running "
                     "(docker compose up -d) and try again.")
MSG_GENERIC_ERROR = "Sorry, something went wrong while searching. Please try again."


@dataclass
class LLMBudget:
    """Claude API ATTEMPTS for one browser session. Not reset by New conversation."""

    limit: int = MAX_LLM_CALLS_PER_SESSION
    used: int = 0

    @property
    def remaining(self) -> int:
        return max(self.limit - self.used, 0)

    @property
    def exhausted(self) -> bool:
        return self.used >= self.limit

    def try_consume(self) -> bool:
        """Count one attempt. Returns False (and counts nothing) once the limit is reached."""
        if self.exhausted:
            return False
        self.used += 1
        return True


class CappedGenerator:
    """Wraps an answer generator so every attempt counts against the session budget."""

    def __init__(self, inner: AnswerGenerator, budget: LLMBudget) -> None:
        self.inner = inner
        self.budget = budget
        self.name = inner.name

    def generate(self, ctx: AnswerContext) -> str:
        if not self.budget.try_consume():
            raise LLMError("Claude call limit reached")
        return self.inner.generate(ctx)


def build_pipeline(conn: Any, generator: AnswerGenerator) -> RagPipeline:
    """One RagPipeline over the configured catalogue scope (hybrid parent-child retrieval)."""
    return RagPipeline(conn, generator=generator, retriever=HybridRetriever(conn))


def make_generator(mode: str) -> AnswerGenerator:
    """Build the generator for a mode. Tests replace this; no paid call happens at build time."""
    return build_generator(mode, LLM_MODEL, LLM_MAX_TOKENS)


def claude_key_configured() -> bool:
    """True if an Anthropic key is available. The value itself is never read into the UI."""
    import os

    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _error_reply(state: ConversationState, text: str) -> ChatReply:
    rid = state.next_reply_id
    state.next_reply_id += 1
    return ChatReply(kind=ERROR, text=text, reply_id=rid)


def respond_diagram(state: ConversationState, part_number: str, assembly_number: int) -> ChatReply:
    """'View diagram' button: reads the cached picture only. No search, no Claude call, no PDF work."""
    try:
        with connect() as conn:
            retriever = HybridRetriever(conn)
            return handle_diagram_click(
                state, part_number, assembly_number,
                lookup=lambda pn: retriever.exact_part_number((pn.upper(),)))
    except DatabaseUnavailableError:
        return _error_reply(state, MSG_DATABASE_DOWN)
    except Exception as exc:
        logger.error("diagram request failed: %s", type(exc).__name__)
        return _error_reply(state, MSG_GENERIC_ERROR)


def respond(state: ConversationState, text: str, *, mode: str, budget: LLMBudget) -> ChatReply:
    """Answer one customer message. Never raises: failures become friendly error replies."""
    notice = ""
    generator: AnswerGenerator = TemplateAnswerer()
    if mode == MODE_ANTHROPIC:
        if budget.exhausted:
            notice = "The Claude call limit for this session has been reached, so this answer is offline."
        else:
            candidate = make_generator(MODE_ANTHROPIC)
            if getattr(candidate, "name", "") == "template":
                notice = "Claude is not available, so this answer is offline."
            else:
                generator = CappedGenerator(candidate, budget)

    try:
        with connect() as conn:
            pipeline = build_pipeline(conn, generator)
            reply = handle_message(
                state, text,
                ask=lambda q: pipeline.ask(q, presentation="cards"),
                analyze=lambda t: process_query(t, pipeline.vocabulary, pipeline.context_words),
                scope=pipeline.info.scope,
                lookup=lambda pn: pipeline.retriever.exact_part_number((pn.upper(),)),
            )
    except DatabaseUnavailableError:
        return _error_reply(state, MSG_DATABASE_DOWN)
    except Exception as exc:  # never show a stack trace or any message text to the customer
        logger.error("chat turn failed: %s", type(exc).__name__)
        return _error_reply(state, MSG_GENERIC_ERROR)

    if reply.source == "template_fallback":
        notice = ("Claude's answer could not be used (unavailable or it did not pass the accuracy "
                  "checks), so the offline answer is shown.")
    reply.notice = notice
    reply.debug["mode_requested"] = mode  # shown only when CHAT_DEBUG is on
    return reply
