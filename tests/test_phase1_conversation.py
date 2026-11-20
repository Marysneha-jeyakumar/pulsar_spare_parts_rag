"""Phase 1: natural selections/confirmations, answer-source labels, concise follow-ups, provider routing.

Pure tests use the stubbed pipeline from test_conversation; service tests use the real database with a
MOCK Claude (no paid calls).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import chat_service
from app.chat_service import MODE_ANTHROPIC, MODE_OFFLINE, LLMBudget, respond
from app.conversation import (
    ANSWER,
    CLARIFY,
    CONFIRMED,
    SMALLTALK,
    ConversationState,
    fallback_reason,
)
from app.llm_client import LLMError, TemplateAnswerer
from tests.test_conversation import AXLE, NUT, SEAL_A, SEAL_B, Pipeline, answer, say, suggest, with_focus


@pytest.fixture()
def state():
    return ConversationState()


def oil_seal(state, pipe):
    pipe.table["oil seal"] = answer([SEAL_A, SEAL_B], outcome="ambiguous")
    return say(state, pipe, "oil seal")


# --- "Oil seal -> Choose option 2" and other natural selections ------------------------------------------------
@pytest.mark.parametrize("text", [
    "Choose option 2", "choose option 2", "option 2", "option number 2", "I choose option 2",
    "I'll take number 2", "I will take option 2 please", "go with the second one", "the second option please",
    "number two", "two", "option two", "2nd", "pick 2", "select number 2", "let's go with 2",
    "number 2 please", "yes the second one", "No. 2",
])
def test_natural_phrases_select_option_two(state, text):
    pipe = Pipeline()
    oil_seal(state, pipe)
    pipe.asked.clear()
    reply = say(state, pipe, text)
    assert pipe.asked == ["tell me about 30151033"], text  # never a new search for the phrase
    assert reply.kind == ANSWER and state.focus == "30151033" and state.pending is None


@pytest.mark.parametrize("text, expected", [
    ("choose option 1", "DE151008"), ("number one", "DE151008"), ("option one", "DE151008"),
    ("the first one", "DE151008"), ("1", "DE151008"), ("the last one", "30151033"),
    ("go with the last option", "30151033"),
])
def test_other_natural_selections(state, text, expected):
    pipe = Pipeline()
    oil_seal(state, pipe)
    pipe.asked.clear()
    say(state, pipe, text)
    assert pipe.asked == [f"tell me about {expected}"]


@pytest.mark.parametrize("text", ["choose option 7", "number nine", "the sixth one"])
def test_out_of_range_selection_keeps_the_list(state, text):
    pipe = Pipeline()
    oil_seal(state, pipe)
    pipe.asked.clear()
    reply = say(state, pipe, text)
    assert reply.kind == CLARIFY and pipe.asked == [] and state.pending is not None


def test_two_numbers_are_not_a_selection(state):
    pipe = Pipeline()
    oil_seal(state, pipe)
    pipe.asked.clear()
    say(state, pipe, "option 1 or option 2")
    assert pipe.asked != ["tell me about DE151008"] and pipe.asked != ["tell me about 30151033"]


def test_choosing_with_nothing_pending_is_explained_not_searched(state):
    pipe = Pipeline()
    for text in ("choose option 2", "number two", "2"):
        reply = say(state, pipe, text)
        assert reply.kind == CLARIFY and "nothing to choose" in reply.text
    assert pipe.asked == []


# --- natural confirmations -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "yes", "yes please", "yes that's it", "yes, that is the one", "yeah that's right", "that's the one",
    "correct", "it is", "sure", "okay", "yep thats correct", "sounds right", "go ahead",
])
def test_natural_confirmations(state, text):
    pipe = Pipeline()
    suggest(state, pipe)
    pipe.asked.clear()
    reply = say(state, pipe, text)
    assert reply.kind == CONFIRMED and pipe.asked == ["tell me about 59150003"], text


@pytest.mark.parametrize("text", [
    "no", "no that's not it", "not that one", "nope", "that's wrong", "that is not right", "not what I meant",
    "wrong one", "no thanks",
])
def test_natural_rejections(state, text):
    pipe = Pipeline()
    suggest(state, pipe)
    pipe.asked.clear()
    reply = say(state, pipe, text)
    assert reply.kind == CLARIFY and state.pending is None and pipe.asked == [], text


def test_yes_but_not_that_one_is_not_a_confirmation(state):
    pipe = Pipeline()
    suggest(state, pipe)
    pipe.asked.clear()
    reply = say(state, pipe, "yes but not that one")
    assert reply.kind != CONFIRMED


def test_ok_thanks_is_small_talk_when_nothing_is_pending(state):
    pipe = Pipeline()
    assert say(state, pipe, "ok thanks").kind == SMALLTALK and pipe.asked == []


# --- contextual follow-ups --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, expected", [
    ("how many does it need?", "what is the quantity of DJ151041"),
    ("how many do I need", "what is the quantity of DJ151041"),
    ("what page is that on?", "which page is DJ151041 on"),
    ("and the part number?", "what is the part number of DJ151041"),
])
def test_contextual_follow_ups(state, text, expected):
    pipe = Pipeline()
    with_focus(state, pipe)
    pipe.asked.clear()
    say(state, pipe, text)
    assert pipe.asked == [expected]


# --- concise follow-ups ----------------------------------------------------------------------------------------------------
def test_attribute_follow_up_is_compact_but_a_new_search_is_not(state):
    pipe = Pipeline()
    first = with_focus(state, pipe)
    assert first.compact is False
    follow = say(state, pipe, "what is its quantity?")
    assert follow.compact is True and follow.records and "quantity" in follow.highlight
    pipe.table["front wheel bearing"] = answer([AXLE])
    assert say(state, pipe, "front wheel bearing").compact is False


def test_selection_and_confirmation_show_full_details_not_compact(state):
    pipe = Pipeline()
    oil_seal(state, pipe)
    assert say(state, pipe, "choose option 2").compact is False
    suggest(state, pipe)
    assert say(state, pipe, "yes").compact is False


# --- answer-source labels and fallback reasons -----------------------------------------------------------------------------------
def labelled(source, problems=()):
    return SimpleNamespace(records=[AXLE], outcome="confident", text="x", source=source, problems=list(problems),
                           analysis=SimpleNamespace(intents=frozenset()),
                           retrieval=SimpleNamespace(reasons=[], status="keyword"), rejected_text="SECRET")


@pytest.mark.parametrize("source, label", [
    ("template", "Offline"), ("anthropic", "Claude"), ("template_fallback", "Offline fallback"),
    ("no_records", "Offline"), ("other_model", "Offline"),
])
def test_source_labels(state, source, label):
    pipe = Pipeline({"front axle": labelled(source)})
    assert say(state, pipe, "front axle").source_label == label


def test_small_talk_has_no_source_label(state):
    assert say(state, Pipeline(), "hello").source_label == ""


@pytest.mark.parametrize("problems, reason", [
    (["Anthropic call failed: APIConnectionError"], "Claude was unavailable"),
    (["Anthropic response unusable (stop_reason=refusal)"], "Claude was unavailable"),
    (["Claude call limit reached"], "Claude call limit reached"),
    (["part-number-like value not in retrieved records: ZZ999999"], "Claude's answer failed the accuracy checks"),
])
def test_fallback_reason_is_a_safe_category(problems, reason):
    got = fallback_reason(labelled("template_fallback", problems))
    assert got == reason and "ZZ999999" not in got and "APIConnection" not in got


def test_no_fallback_reason_for_normal_answers():
    assert fallback_reason(labelled("anthropic")) == "" and fallback_reason(labelled("template")) == ""


# --- provider routing with a MOCK Claude (real database, no network) -----------------------------------------------------------------
class MockClaude:
    name = "anthropic"

    def __init__(self, behaviour="distinct"):
        self.behaviour, self.calls, self.contexts = behaviour, 0, []

    def generate(self, ctx):
        self.calls += 1
        self.contexts.append(ctx)
        if self.behaviour == "distinct":
            return "CLAUDE-STYLE: the part you want is " + ", ".join(r.part_number for r in ctx.records) + "."
        if self.behaviour == "same":
            return TemplateAnswerer().generate(ctx)
        if self.behaviour == "error":
            raise LLMError("Anthropic call failed: APIConnectionError")
        return "The part is ZZ999999."  # invented


def with_mock(monkeypatch, behaviour="distinct"):
    mock = MockClaude(behaviour)
    monkeypatch.setattr(chat_service, "make_generator", lambda mode: mock)
    return mock


def test_claude_mode_really_uses_claude_text_not_the_offline_text(monkeypatch, pipeline):
    mock = with_mock(monkeypatch)
    cl = respond(ConversationState(), "front axle", mode=MODE_ANTHROPIC, budget=LLMBudget())
    off = respond(ConversationState(), "front axle", mode=MODE_OFFLINE, budget=LLMBudget())
    assert cl.text.startswith("CLAUDE-STYLE") and cl.source_label == "Claude" and mock.calls == 1
    assert off.text != cl.text and off.source_label == "Offline"
    assert cl.records == off.records  # same verified records either way


def test_identical_text_is_possible_and_the_label_still_tells_the_truth(monkeypatch, pipeline):
    with_mock(monkeypatch, "same")
    cl = respond(ConversationState(), "front axle", mode=MODE_ANTHROPIC, budget=LLMBudget())
    off = respond(ConversationState(), "front axle", mode=MODE_OFFLINE, budget=LLMBudget())
    # Claude's own short wording is shown for one confident record; offline shows the standard lead.
    assert (cl.source_label, off.source_label) == ("Claude", "Offline")


def test_claude_only_receives_verified_records_and_cards_presentation(monkeypatch, pipeline):
    mock = with_mock(monkeypatch)
    respond(ConversationState(), "front axle", mode=MODE_ANTHROPIC, budget=LLMBudget())
    ctx = mock.contexts[0]
    assert ctx.presentation == "cards" and [r.part_number for r in ctx.records] == ["DJ151041"]


def test_failures_are_labelled_offline_fallback_with_a_safe_reason(monkeypatch, pipeline):
    with_mock(monkeypatch, "error")
    r1 = respond(ConversationState(), "front axle", mode=MODE_ANTHROPIC, budget=LLMBudget())
    assert (r1.source_label, r1.fallback_reason) == ("Offline fallback", "Claude was unavailable")
    with_mock(monkeypatch, "invented")
    r2 = respond(ConversationState(), "front axle", mode=MODE_ANTHROPIC, budget=LLMBudget())
    assert (r2.source_label, r2.fallback_reason) == ("Offline fallback", "Claude's answer failed the accuracy checks")
    assert "ZZ999999" not in repr(r2)


def test_exhausted_budget_routes_to_offline_without_calling_claude(monkeypatch, pipeline):
    mock = with_mock(monkeypatch)
    budget = LLMBudget(limit=1, used=1)
    reply = respond(ConversationState(), "front axle", mode=MODE_ANTHROPIC, budget=budget)
    assert mock.calls == 0 and reply.source_label == "Offline" and "limit" in reply.notice


def test_follow_up_goes_through_claude_with_database_records_only(monkeypatch, pipeline):
    mock = with_mock(monkeypatch)
    state, budget = ConversationState(), LLMBudget()
    respond(state, "front axle", mode=MODE_ANTHROPIC, budget=budget)
    reply = respond(state, "what is its quantity?", mode=MODE_ANTHROPIC, budget=budget)
    assert reply.compact and reply.source_label == "Claude" and mock.calls == 2 and budget.used == 2
    assert mock.contexts[1].records[0].quantity == 1  # fetched again from PostgreSQL


def test_selection_phrase_with_real_database(pipeline):
    state = ConversationState()
    respond(state, "find the oil seal", mode=MODE_OFFLINE, budget=LLMBudget())
    reply = respond(state, "Choose option 2", mode=MODE_OFFLINE, budget=LLMBudget())
    assert reply.kind == ANSWER and [r.part_number for r in reply.records] == ["30151033"]


