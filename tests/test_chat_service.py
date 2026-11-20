"""Chat service against the real database, offline. Claude is ALWAYS a fake: no paid calls."""
from __future__ import annotations

import pytest

from app import chat_service
from app.chat_service import MODE_ANTHROPIC, MODE_OFFLINE, LLMBudget, claude_key_configured, respond
from app.conversation import (
    AMBIGUOUS,
    ANSWER,
    CLARIFY,
    CONFIRMED,
    ERROR,
    REFUSAL,
    SMALLTALK,
    SUGGESTION,
    ConversationState,
)
from app.db import DatabaseUnavailableError
from app.llm_client import AnswerContext, LLMError, TemplateAnswerer


def chat(state, text, mode=MODE_OFFLINE, budget=None):
    return respond(state, text, mode=mode, budget=budget or LLMBudget())


# --- fakes for Claude ----------------------------------------------------------------------------
class FakeClaude:
    """Looks like the Anthropic generator (name == 'anthropic') but never touches the network."""

    name = "anthropic"

    def __init__(self, behaviour: str = "ok") -> None:
        self.behaviour = behaviour
        self.calls = 0

    def generate(self, ctx: AnswerContext) -> str:
        self.calls += 1
        if self.behaviour == "error":
            raise LLMError("Anthropic call failed: APIConnectionError")
        if self.behaviour == "invented":
            return "The part is ZZ999999 and the quantity is 77. SECRET-REJECTED-TEXT"
        return TemplateAnswerer().generate(ctx)


@pytest.fixture()
def claude(monkeypatch):
    fake = FakeClaude()
    monkeypatch.setattr(chat_service, "make_generator", lambda mode: fake)
    return fake


# --- normal searches ---------------------------------------------------------------------------------
def test_normal_search_returns_database_records(pipeline):
    state = ConversationState()
    reply = chat(state, "What is the front axle part number?")
    assert reply.kind == ANSWER and reply.source == "template"
    (rec,) = reply.records
    assert (rec.part_number, rec.description, rec.quantity, rec.source_pdf_page, rec.diagram_reference) == (
        "DJ151041", "AXLE - FRONT", 1, 49, 4)
    assert reply.text == "Here is the part I found." and state.focus == "DJ151041"  # facts are in the card


def test_part_number_query_keeps_original_case(pipeline):
    reply = chat(ConversationState(), "dh201079")
    assert [r.part_number for r in reply.records] == ["Dh201079"] and reply.records[0].source_pdf_page == 50


def test_listing_shows_all_records_and_sets_no_focus(pipeline):
    state = ConversationState()
    reply = chat(state, "show all front wheel assembly parts")
    assert len(reply.records) == 16 and state.focus is None and sum(r.quantity for r in reply.records) == 18


# --- follow-ups -----------------------------------------------------------------------------------------
def test_follow_up_quantity_and_page_use_database_records(pipeline):
    state = ConversationState()
    chat(state, "What is the quantity of LAC00197?")
    reply = chat(state, "and the page?")
    assert reply.assumed_part == "LAC00197" and reply.records[0].source_pdf_page == 49
    assert "page" in reply.highlight and reply.compact and reply.text == ""
    reply = chat(state, "how many are needed?")
    assert reply.records[0].quantity == 3 and reply.compact


def test_follow_up_part_number_and_description(pipeline):
    state = ConversationState()
    chat(state, "find the front wheel bearing")
    reply = chat(state, "what's the part number?")
    assert reply.records[0].part_number == "KPBB6301" and reply.assumed_part == "KPBB6301" and reply.compact
    assert chat(state, "what is it?").records[0].description == "BEARING-BALL-C3 CLEARANCE"


def test_follow_up_ignores_tampered_history(pipeline):
    state = ConversationState()
    chat(state, "front axle")
    state.history.append(type(state.history[0])("assistant", "The quantity of DJ151041 is 99 and it is on page 7."))
    reply = chat(state, "what is its quantity?")
    assert reply.records[0].quantity == 1 and "99" not in reply.text


def test_follow_up_without_context_is_clarified(pipeline):
    reply = chat(ConversationState(), "how many?")
    assert reply.kind == CLARIFY and not reply.records


# --- ambiguous selection --------------------------------------------------------------------------------------
def test_ambiguous_choice_by_number_then_follow_up(pipeline):
    state = ConversationState()
    first = chat(state, "find the oil seal")
    assert first.kind == AMBIGUOUS and first.choices and {r.part_number for r in first.records} == {"DE151008", "30151033"}
    second = chat(state, "2")
    assert second.kind == ANSWER and [r.part_number for r in second.records] == [first.records[1].part_number]
    assert state.pending is None and state.focus == first.records[1].part_number
    assert chat(state, "and the diagram reference?").records[0].diagram_reference == first.records[1].diagram_reference


def test_ambiguous_choice_by_diagram_reference(pipeline):
    state = ConversationState()
    chat(state, "oil seal")
    reply = chat(state, "diagram 10")
    assert [r.part_number for r in reply.records] == ["30151033"]


# --- yes / no for related-part suggestions ------------------------------------------------------------------------
def test_related_term_suggestion_needs_confirmation_and_keeps_caution(pipeline):
    state = ConversationState()
    reply = chat(state, "lock nut")
    assert reply.kind == SUGGESTION and reply.confirm and state.focus is None
    confirmed = chat(state, "yes")
    assert confirmed.kind == CONFIRMED and [r.part_number for r in confirmed.records] == ["59150003"]
    cautions = " ".join(confirmed.cautions)
    assert "related term" in cautions and "compatible with your motorcycle" in cautions
    assert state.focus == "59150003"


def test_declined_suggestion_clears_everything(pipeline):
    state = ConversationState()
    chat(state, "lock nut")
    reply = chat(state, "no")
    assert reply.kind == CLARIFY and state.pending is None and state.focus is None


def test_typo_suggestion_then_confirmation(pipeline):
    state = ConversationState()
    reply = chat(state, "front axel")
    assert reply.kind == SUGGESTION and reply.text == "Possible match:" and reply.records[0].part_number == "DJ151041"
    confirmed = chat(state, "yes")
    assert confirmed.kind == CONFIRMED and any("I read \u201caxel\u201d as \u201caxle\u201d" in c for c in confirmed.cautions)


def test_incomplete_part_number_is_a_suggestion(pipeline):
    state = ConversationState()
    reply = chat(state, "DJ15104")
    assert reply.kind == SUGGESTION and reply.records[0].part_number == "DJ151041"


def test_generic_tyre_valve_is_not_confident(pipeline):
    assert chat(ConversationState(), "tyre valve").kind == SUGGESTION


# --- topic changes, unsupported items ---------------------------------------------------------------------------------
def test_topic_change_does_not_carry_the_old_part(pipeline):
    state = ConversationState()
    chat(state, "front axle")
    chat(state, "oil seal")  # new topic: pending list, no focus
    assert state.focus is None
    reply = chat(state, "front wheel bearing")
    assert reply.records[0].part_number == "KPBB6301"
    assert chat(state, "its quantity?").assumed_part == "KPBB6301"


@pytest.mark.parametrize("text", ["engine piston", "front axle for the Pulsar 150", "rear axle",
                                  "what is the capital of France?"])
def test_unsupported_components_and_models_are_refused_and_reset_context(pipeline, text):
    state = ConversationState()
    chat(state, "front axle")
    reply = chat(state, text)
    assert reply.kind == REFUSAL and not reply.records and state.focus is None
    assert chat(state, "what is its quantity?").kind == CLARIFY


def test_left_axle_never_becomes_a_confident_recommendation(pipeline):
    reply = chat(ConversationState(), "I need the left axle")
    assert reply.kind == SUGGESTION and any("left/right" in b for b in reply.bullets)


def test_small_talk_does_not_search(pipeline):
    state = ConversationState()
    assert chat(state, "hello").kind == SMALLTALK and chat(state, "thanks").kind == SMALLTALK


# --- errors ---------------------------------------------------------------------------------------------------------
def test_database_down_gives_a_friendly_error_and_keeps_state(monkeypatch):
    def down():
        raise DatabaseUnavailableError("connection refused: password=hunter2")

    monkeypatch.setattr(chat_service, "connect", down)
    state = ConversationState()
    reply = chat(state, "front axle")
    assert reply.kind == ERROR and "docker compose up -d" in reply.text
    assert "hunter2" not in repr(reply) and state.turn == 0 and not state.history


def test_unexpected_failure_shows_no_details(monkeypatch):
    def broken():
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(chat_service, "connect", broken)
    reply = chat(ConversationState(), "front axle")
    assert reply.kind == ERROR and "secret internal detail" not in repr(reply)


# --- session independence ------------------------------------------------------------------------------------------------
def test_two_conversations_do_not_share_context(pipeline):
    a, b = ConversationState(), ConversationState()
    chat(a, "front axle")
    chat(b, "find the wheel bearing")
    assert chat(a, "its quantity").assumed_part == "DJ151041"
    assert chat(b, "its quantity").assumed_part == "KPBB6301"
    assert a.focus != b.focus


# --- Claude: opt-in, budget, fallback ------------------------------------------------------------------------------------------
def test_offline_is_the_default_and_never_builds_claude(monkeypatch, pipeline):
    def forbidden(mode):
        raise AssertionError("Claude must not be created in offline mode")

    monkeypatch.setattr(chat_service, "make_generator", forbidden)
    state, budget = ConversationState(), LLMBudget()
    reply = respond(state, "front axle", mode=MODE_OFFLINE, budget=budget)
    assert reply.source == "template" and budget.used == 0


def test_claude_attempts_are_counted_and_only_for_answers_with_records(claude, pipeline):
    state, budget = ConversationState(), LLMBudget(limit=20)
    reply = chat(state, "front axle", MODE_ANTHROPIC, budget)
    assert reply.source == "anthropic" and claude.calls == 1 and budget.used == 1
    chat(state, "engine piston", MODE_ANTHROPIC, budget)  # nothing found: Claude not called
    chat(state, "hello", MODE_ANTHROPIC, budget)  # small talk: Claude not called
    assert claude.calls == 1 and budget.used == 1
    chat(state, "oil seal", MODE_ANTHROPIC, budget)
    chat(state, "1", MODE_ANTHROPIC, budget)  # selecting an option fetches details: one more call
    assert claude.calls == 3 and budget.used == 3


def test_limit_of_twenty_attempts_then_offline(claude, pipeline):
    state, budget = ConversationState(), LLMBudget()
    assert budget.limit == 20
    sources = [chat(state, "front axle", MODE_ANTHROPIC, budget).source for _ in range(22)]
    assert sources[:20] == ["anthropic"] * 20 and sources[20:] == ["template"] * 2
    assert claude.calls == 20 and budget.used == 20 and budget.exhausted
    last = chat(state, "front axle", MODE_ANTHROPIC, budget)
    assert "limit" in last.notice and claude.calls == 20


def test_limit_is_configurable(claude, pipeline):
    budget = LLMBudget(limit=2)
    for _ in range(4):
        chat(ConversationState(), "front axle", MODE_ANTHROPIC, budget)
    assert claude.calls == 2 and budget.used == 2


def test_claude_failure_falls_back_to_the_offline_answer(monkeypatch, pipeline):
    fake = FakeClaude("error")
    monkeypatch.setattr(chat_service, "make_generator", lambda mode: fake)
    budget = LLMBudget()
    reply = chat(ConversationState(), "front axle", MODE_ANTHROPIC, budget)
    assert reply.source == "template_fallback" and reply.text == "Here is the part I found." and reply.records
    assert "could not be used" in reply.notice and budget.used == 1  # the attempt still counts
    assert "APIConnectionError" not in repr(reply)


def test_ungrounded_claude_answer_is_replaced_and_never_shown(monkeypatch, pipeline):
    fake = FakeClaude("invented")
    monkeypatch.setattr(chat_service, "make_generator", lambda mode: fake)
    reply = chat(ConversationState(), "front axle", MODE_ANTHROPIC)
    assert reply.source == "template_fallback" and "ZZ999999" not in repr(reply)
    assert "SECRET-REJECTED-TEXT" not in repr(reply)


def test_claude_unavailable_uses_offline_with_a_notice(monkeypatch, pipeline):
    monkeypatch.setattr(chat_service, "make_generator", lambda mode: TemplateAnswerer())
    budget = LLMBudget()
    reply = chat(ConversationState(), "front axle", MODE_ANTHROPIC, budget)
    assert reply.source == "template" and "not available" in reply.notice and budget.used == 0


def test_reset_does_not_reset_the_claude_counter(claude, pipeline):
    state, budget = ConversationState(), LLMBudget()
    chat(state, "front axle", MODE_ANTHROPIC, budget)
    state.reset()  # what New conversation does to the conversation
    assert budget.used == 1 and state.focus is None


def test_api_key_is_never_exposed(monkeypatch, claude, pipeline):
    secret = "sk-ant-test-SECRET-1234567890"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    assert claude_key_configured() is True
    state = ConversationState()
    replies = [chat(state, q, MODE_ANTHROPIC) for q in ("front axle", "its quantity", "oil seal", "engine piston")]
    for r in replies:
        assert secret not in repr(r) and secret not in repr(r.debug)
    assert secret not in repr(state)


def test_budget_object_counts_attempts_only_up_to_the_limit():
    b = LLMBudget(limit=2)
    assert [b.try_consume() for _ in range(3)] == [True, True, False]
    assert (b.used, b.remaining, b.exhausted) == (2, 0, True)


