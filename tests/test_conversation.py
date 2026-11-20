"""Conversation manager: pure logic with a stubbed pipeline (no database, no Streamlit, no network)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.conversation import (
    AMBIGUOUS,
    ANSWER,
    CAUTION_CONFIRMATION,
    CLARIFY,
    CONFIRMED,
    MAX_HISTORY,
    MAX_INPUT_CHARS,
    PENDING_TTL,
    REFUSAL,
    SMALLTALK,
    SUGGESTION,
    ConversationState,
    handle_message,
)
from app.query_processor import process_query
from tests.test_grounding import rec

VOCAB = frozenset(
    "axle front wheel bearing ball seal oil sensor speed assy tyre valve tubeless spacer assembly circlip "
    "internal disc brake dia bolt socket step nut washer plain small plate drive for speedometer gear".split()
)
CONTEXT = frozenset({"front", "wheel", "assembly", "disc", "brake", "pulsar"})

AXLE = rec("DJ151041", "AXLE - FRONT", 1, 49, 4, 4)
BEARING = rec("KPBB6301", "BEARING-BALL-C3 CLEARANCE", 1, 49, 7, 7)
SEAL_A = rec("DE151008", "SEAL - OIL", 1, 49, 5, 5)
SEAL_B = rec("30151033", "SEAL - OIL", 1, 49, 10, 10)
NUT = rec("59150003", "NUT U - M12", 1, 50, 15, 15)


def answer(records, outcome="confident", text="x", source="template", reasons=(), intents=()):
    return SimpleNamespace(
        records=list(records), outcome=outcome if records else "none", text=text, source=source,
        analysis=SimpleNamespace(intents=frozenset(intents)),
        retrieval=SimpleNamespace(reasons=list(reasons), status="keyword") if records else None,
        rejected_text="SHOULD-NEVER-LEAK",
    )


class Pipeline:
    """Stub: maps a question to a prepared answer and records every question asked."""

    def __init__(self, table: dict[str, object] | None = None) -> None:
        self.table = table or {}
        self.asked: list[str] = []

    def ask(self, question: str):
        self.asked.append(question)
        if question in self.table:
            return self.table[question]
        for pn in ("DJ151041", "KPBB6301", "DE151008", "30151033", "59150003"):
            if pn in question.upper():
                return answer([{"DJ151041": AXLE, "KPBB6301": BEARING, "DE151008": SEAL_A,
                                "30151033": SEAL_B, "59150003": NUT}[pn]])
        return answer([], source="no_records")

    def analyze(self, text: str):
        return process_query(text, VOCAB, CONTEXT)


def say(state, pipe, text):
    return handle_message(state, text, pipe.ask, pipe.analyze, scope="Pulsar N-125")


@pytest.fixture()
def state():
    return ConversationState()


def with_focus(state, pipe, pn_question="front axle"):
    pipe.table[pn_question] = answer([AXLE])
    return say(state, pipe, pn_question)


# --- small talk and commands (no search) -----------------------------------------------------------
@pytest.mark.parametrize("text, fragment", [
    ("hi", "Hello"), ("Hello there!", "Hello"), ("good morning", "Hello"),
    ("thanks", "welcome"), ("thank you so much", "welcome"),
    ("bye", "Goodbye"), ("that's all", "Goodbye"),
    ("help", "follow-ups"), ("what can you do?", "follow-ups"),
])
def test_small_talk_needs_no_search(state, text, fragment):
    pipe = Pipeline()
    reply = say(state, pipe, text)
    assert reply.kind == SMALLTALK and fragment in reply.text and pipe.asked == []


def test_start_over_clears_focus_and_pending(state):
    pipe = Pipeline()
    with_focus(state, pipe)
    reply = say(state, pipe, "start over")
    assert reply.kind == SMALLTALK and state.focus is None and state.pending is None


def test_empty_message_asks_for_input(state):
    pipe = Pipeline()
    assert say(state, pipe, "   ").kind == CLARIFY and pipe.asked == []


# --- normal searches ----------------------------------------------------------------------------------
def test_new_question_goes_to_the_pipeline_unchanged_and_sets_focus(state):
    pipe = Pipeline({"front axle": answer([AXLE])})
    reply = say(state, pipe, "front axle")
    assert pipe.asked == ["front axle"] and reply.kind == ANSWER and reply.records == [AXLE]
    assert state.focus == "DJ151041" and state.pending is None


def test_part_number_query_sets_focus(state):
    pipe = Pipeline()
    reply = say(state, pipe, "dj151041")
    assert reply.kind == ANSWER and state.focus == "DJ151041"


def test_manager_never_keeps_the_rag_answer_or_rejected_text(state):
    pipe = Pipeline({"front axle": answer([AXLE])})
    reply = say(state, pipe, "front axle")
    assert "SHOULD-NEVER-LEAK" not in repr(reply) and "SHOULD-NEVER-LEAK" not in repr(state)


def test_input_is_truncated(state):
    pipe = Pipeline()
    say(state, pipe, "axle " * 400)
    assert len(pipe.asked[0]) <= MAX_INPUT_CHARS


# --- follow-ups: facts come from a rewritten, explicit question ----------------------------------------
@pytest.mark.parametrize("text, expected_query, highlight", [
    ("what is its quantity?", "what is the quantity of DJ151041", "quantity"),
    ("how many are needed", "what is the quantity of DJ151041", "quantity"),
    ("and the page?", "which page is DJ151041 on", "page"),
    ("which page is it on", "which page is DJ151041 on", "page"),
    ("what's the part number?", "what is the part number of DJ151041", "part_number"),
    ("diagram reference?", "DJ151041 diagram reference", "diagram"),
    ("tell me more", "tell me about DJ151041", "description"),
    ("which assembly is it in?", "tell me about DJ151041", "assembly"),
])
def test_follow_up_is_rewritten_with_the_part_number(state, text, expected_query, highlight):
    pipe = Pipeline()
    with_focus(state, pipe)
    pipe.asked.clear()
    reply = say(state, pipe, text)
    assert pipe.asked == [expected_query]
    assert reply.assumed_part == "DJ151041" and highlight in reply.highlight
    assert state.focus == "DJ151041"


def test_follow_up_does_not_use_previous_assistant_text(state):
    pipe = Pipeline()
    with_focus(state, pipe)
    state.history.append(type(state.history[0])("assistant", "The quantity of DJ151041 is 99."))
    pipe.asked.clear()
    say(state, pipe, "what is its quantity?")
    assert pipe.asked == ["what is the quantity of DJ151041"]  # re-asked, nothing reused


def test_follow_up_without_context_asks_which_part(state):
    pipe = Pipeline()
    reply = say(state, pipe, "what is the quantity?")
    assert reply.kind == CLARIFY and "Which part" in reply.text and pipe.asked == []


def test_message_with_its_own_part_is_a_new_question_not_a_follow_up(state):
    pipe = Pipeline()
    with_focus(state, pipe)
    pipe.asked.clear()
    pipe.table["quantity of the bearing"] = answer([BEARING])
    reply = say(state, pipe, "quantity of the bearing")
    assert pipe.asked == ["quantity of the bearing"] and state.focus == "KPBB6301"
    assert reply.assumed_part is None


# --- topic changes ------------------------------------------------------------------------------------------
def test_topic_change_replaces_the_focus(state):
    pipe = Pipeline()
    with_focus(state, pipe)
    pipe.table["find the wheel bearing"] = answer([BEARING])
    say(state, pipe, "find the wheel bearing")
    pipe.asked.clear()
    say(state, pipe, "and its quantity?")
    assert pipe.asked == ["what is the quantity of KPBB6301"]


def test_failed_search_does_not_leave_the_old_part_behind(state):
    pipe = Pipeline()
    with_focus(state, pipe)
    reply = say(state, pipe, "engine piston")
    assert reply.kind == REFUSAL and state.focus is None
    pipe.asked.clear()
    assert say(state, pipe, "what is its quantity?").kind == CLARIFY and pipe.asked == []


def test_unsupported_motorcycle_is_refused_and_does_not_reuse_context(state):
    pipe = Pipeline({"is it compatible with a Pulsar 150?": answer([], source="other_model")})
    with_focus(state, pipe)
    reply = say(state, pipe, "is it compatible with a Pulsar 150?")
    assert reply.kind == REFUSAL and state.focus is None


def test_message_without_any_part_keeps_the_focus(state):
    pipe = Pipeline({"???": answer([], source="clarification")})
    with_focus(state, pipe)
    reply = say(state, pipe, "???")
    assert reply.kind == CLARIFY and state.focus == "DJ151041"


# --- ambiguous results: numbered selection ------------------------------------------------------------------------
def ambiguous(state, pipe):
    pipe.table["oil seal"] = answer([SEAL_A, SEAL_B], outcome="ambiguous")
    return say(state, pipe, "oil seal")


def test_ambiguous_result_creates_a_numbered_pending_list(state):
    pipe = Pipeline()
    reply = ambiguous(state, pipe)
    assert reply.kind == AMBIGUOUS and reply.choices and len(reply.records) == 2
    assert state.pending and [o.part_number for o in state.pending.options] == ["DE151008", "30151033"]
    assert state.focus is None


@pytest.mark.parametrize("text, expected", [
    ("2", "30151033"), ("number 1", "DE151008"), ("option 2 please", "30151033"),
    ("the second one", "30151033"), ("the first", "DE151008"), ("last one", "30151033"),
    ("diagram 10", "30151033"), ("callout 5", "DE151008"), ("ref 10", "30151033"),
])
def test_numbered_selection_fetches_that_part_again(state, text, expected):
    pipe = Pipeline()
    ambiguous(state, pipe)
    pipe.asked.clear()
    reply = say(state, pipe, text)
    assert pipe.asked == [f"tell me about {expected}"]
    assert reply.kind == ANSWER and state.focus == expected and state.pending is None


def test_out_of_range_number_keeps_the_list(state):
    pipe = Pipeline()
    ambiguous(state, pipe)
    pipe.asked.clear()
    reply = say(state, pipe, "7")
    assert reply.kind == CLARIFY and "between 1 and 2" in reply.text
    assert pipe.asked == [] and state.pending is not None


def test_attribute_question_while_a_list_is_pending_asks_which_one(state):
    pipe = Pipeline()
    ambiguous(state, pipe)
    pipe.asked.clear()
    reply = say(state, pipe, "what is the quantity?")
    assert reply.kind == CLARIFY and pipe.asked == [] and state.pending is not None


def test_bare_yes_on_a_list_asks_which_one(state):
    pipe = Pipeline()
    ambiguous(state, pipe)
    reply = say(state, pipe, "yes")
    assert reply.kind == CLARIFY and state.pending is not None


def test_new_question_cancels_the_pending_list(state):
    pipe = Pipeline({"front axle": answer([AXLE])})
    ambiguous(state, pipe)
    say(state, pipe, "front axle")
    assert state.pending is None and state.focus == "DJ151041"


def test_unrecognised_reply_re_asks_with_the_list(state):
    pipe = Pipeline()
    ambiguous(state, pipe)
    reply = say(state, pipe, "hmm")
    assert reply.kind == CLARIFY and state.pending is not None


# --- related-part suggestions: explicit confirmation ---------------------------------------------------------------
REASONS = ["'lock nut' is only a related term for 'nut', not an equivalent"]


def suggest(state, pipe, records=(NUT,), reasons=REASONS):
    pipe.table["lock nut"] = answer(list(records), outcome="suggestion", reasons=reasons)
    return say(state, pipe, "lock nut")


def test_suggestion_is_pending_not_focused(state):
    pipe = Pipeline()
    reply = suggest(state, pipe)
    assert reply.kind == SUGGESTION and reply.confirm
    assert state.focus is None and state.pending.kind == "suggestion"


def test_yes_confirms_and_keeps_the_original_caution(state):
    pipe = Pipeline()
    suggest(state, pipe)
    pipe.asked.clear()
    reply = say(state, pipe, "yes")
    assert pipe.asked == ["tell me about 59150003"]  # facts fetched again
    assert reply.kind == CONFIRMED and state.focus == "59150003" and state.pending is None
    assert any("related term" in c for c in reply.cautions)
    assert CAUTION_CONFIRMATION in reply.cautions
    assert "compatible with your motorcycle" in CAUTION_CONFIRMATION


@pytest.mark.parametrize("text", ["yes", "yeah", "yep", "sure", "ok", "correct", "that's right", "y"])
def test_yes_variants_confirm(state, text):
    pipe = Pipeline()
    suggest(state, pipe)
    assert say(state, pipe, text).kind == CONFIRMED


@pytest.mark.parametrize("text", ["no", "nope", "wrong", "not that", "no thanks"])
def test_no_declines_and_clears_the_suggestion(state, text):
    pipe = Pipeline()
    suggest(state, pipe)
    pipe.asked.clear()
    reply = say(state, pipe, text)
    assert reply.kind == CLARIFY and state.pending is None and state.focus is None and pipe.asked == []


def test_picking_one_of_several_suggestions_is_a_confirmation_with_caution(state):
    pipe = Pipeline()
    suggest(state, pipe, records=(SEAL_A, SEAL_B), reasons=["'grease seal' is only a related term for 'oil seal', not an equivalent"])
    reply = say(state, pipe, "2")
    assert reply.kind == CONFIRMED and state.focus == "30151033"
    assert any("related term" in c for c in reply.cautions) and CAUTION_CONFIRMATION in reply.cautions


def test_typo_suggestion_keeps_its_reason_after_confirmation(state):
    pipe = Pipeline()
    pipe.table["front axel"] = answer([AXLE], outcome="suggestion", reasons=["I read 'axel' as 'axle'"])
    say(state, pipe, "front axel")
    reply = say(state, pipe, "yes")
    assert any("I read \u201caxel\u201d as \u201caxle\u201d" in c for c in reply.cautions)


def test_yes_or_no_without_anything_pending_is_clarified(state):
    pipe = Pipeline()
    for text in ("yes", "no"):
        reply = say(state, pipe, text)
        assert reply.kind == CLARIFY and "not sure what you're confirming" in reply.text
    assert pipe.asked == []


def test_pending_list_expires(state):
    pipe = Pipeline()
    suggest(state, pipe)
    for _ in range(PENDING_TTL + 1):
        say(state, pipe, "thanks")
    pipe.asked.clear()
    reply = say(state, pipe, "yes")
    assert "not sure what you're confirming" in reply.text and pipe.asked == []


# --- state handling ---------------------------------------------------------------------------------------------------
def test_reset_clears_everything_about_the_conversation(state):
    pipe = Pipeline()
    ambiguous(state, pipe)
    state.reset()
    assert (state.turn, state.focus, state.pending, len(state.history), state.next_reply_id) == (0, None, None, 0, 1)


def test_history_is_bounded(state):
    pipe = Pipeline()
    for _ in range(MAX_HISTORY):
        say(state, pipe, "thanks")
    assert len(state.history) == MAX_HISTORY


def test_failed_turn_leaves_the_state_unchanged(state):
    pipe = Pipeline()
    with_focus(state, pipe)
    before = (state.turn, state.focus, state.pending, state.next_reply_id, len(state.history))

    def boom(question):
        raise RuntimeError("database exploded")

    with pytest.raises(RuntimeError):
        handle_message(state, "what is its quantity?", boom, pipe.analyze)
    assert (state.turn, state.focus, state.pending, state.next_reply_id, len(state.history)) == before


def test_conversations_are_independent_objects():
    a, b = ConversationState(), ConversationState()
    pipe = Pipeline()
    with_focus(a, pipe)
    assert a.focus == "DJ151041" and b.focus is None and b.history is not a.history


def test_reply_ids_increase_so_stale_buttons_can_be_recognised(state):
    pipe = Pipeline()
    first = suggest(state, pipe)
    second = say(state, pipe, "thanks")
    assert second.reply_id > first.reply_id

