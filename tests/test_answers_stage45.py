"""Answer wording for suggestions, conflicts and rejected LLM text (live database, no paid calls)."""
from __future__ import annotations

import logging

from app.grounding import validate_answer
from app.llm_client import AnswerContext, build_user_prompt
from app.rag import RagPipeline
from tests.test_grounding import rec
from tests.test_rag import FakeLLM

ALL_PART_NUMBERS = ["JF131010", "DK151026", "56DH2Z9L", "DJ151041", "DE151008", "DE151012", "KPBB6301",
                    "DE151006", "KEBB3515", "30151033", "JZ131949", "LAC00197", "DS151058", "KDAA1222",
                    "59150003", "Dh201079"]


def test_typo_answer_is_labelled_suggestion(pipeline):
    a = pipeline.ask("front axel")
    assert a.outcome == "suggestion" and "Did you mean DJ151041" in a.text
    assert "only a suggestion" in a.text and "I read 'axel' as 'axle'" in a.text
    assert "DJ151041 is" not in a.text  # never worded as a confirmed answer


def test_incomplete_part_number_answer(pipeline):
    a = pipeline.ask("LAC0197")
    assert a.outcome == "suggestion" and "Did you mean LAC00197" in a.text
    assert a.problems == []  # the typed token appears in system text, which is allowed


def test_unmatched_qualifier_answer_says_why(pipeline):
    # "hub" is not a catalogue word and not in the synonym dictionary.
    a = pipeline.ask("hub bearing")
    assert "Did you mean KPBB6301" in a.text and "no record contains 'hub'" in a.text


def test_related_term_answer_says_it_is_only_related(pipeline):
    a = pipeline.ask("lock nut")  # approved related phrase for "nut"
    assert a.outcome == "suggestion" and "Did you mean 59150003" in a.text
    assert "'lock nut' is only a related term for 'nut', not an equivalent" in a.text


def test_generic_tyre_valve_answer_is_a_suggestion_not_a_confirmation(pipeline):
    a = pipeline.ask("tyre valve")
    assert a.outcome == "suggestion" and "Did you mean DK151026" in a.text
    assert "only a related term" in a.text and "DK151026 is" not in a.text


def test_equivalent_synonym_answer_reports_the_match(pipeline):
    a = pipeline.ask("flat washer")
    assert a.outcome == "confident" and "KDAA1222" in a.text
    assert "matched 'flat washer' as the equivalent catalogue term 'washer plain'" in a.text


def test_ambiguous_answer_asks_to_choose(pipeline):
    a = pipeline.ask("oil seal")
    assert a.outcome == "ambiguous" and "Tell me which one" in a.text


def test_conflict_answer_names_both_modifiers_and_no_part(pipeline):
    a = pipeline.ask("rear axle")
    assert a.source == "no_records" and a.records == []
    assert '"rear"' in a.text and '"front"' in a.text
    assert not any(pn in a.text for pn in ALL_PART_NUMBERS)


def test_external_circlip_not_matched_to_internal(pipeline):
    a = pipeline.ask("do you have an external circlip?")
    assert a.records == [] and '"external"' in a.text and '"internal"' in a.text


def test_confident_answers_unchanged(pipeline):
    a = pipeline.ask("What is the quantity of LAC00197?")
    assert a.outcome == "confident" and " is 3." in a.text


# --- rejected LLM text stays out of customer output -----------------------------------------------------------
def test_rejected_llm_text_is_kept_separately_and_not_logged(conn, caplog):
    bad = "The front axle is DJ151999, quantity 9."
    llm = FakeLLM(bad)
    with caplog.at_level(logging.DEBUG):
        a = RagPipeline(conn, generator=llm).ask("What is the front axle part number?")
    assert a.source == "template_fallback" and a.rejected_text == bad
    assert bad not in a.text and "DJ151999" not in a.text
    assert bad not in caplog.text and "DJ151999" not in caplog.text.replace(
        "part-number-like value not in retrieved records: DJ151999", "")


def test_no_rejected_text_when_answer_is_grounded(conn):
    good = "The front axle is DJ151041 (AXLE - FRONT). It is on page 49."
    a = RagPipeline(conn, generator=FakeLLM(good)).ask("What is the front axle part number?")
    assert a.rejected_text is None and a.text == good


def test_llm_failure_has_no_rejected_text(conn):
    from app.llm_client import LLMError
    a = RagPipeline(conn, generator=FakeLLM(LLMError("boom"))).ask("front axle")
    assert a.source == "template_fallback" and a.rejected_text is None


# --- grounding of system-produced tokens ------------------------------------------------------------------------
def test_typed_near_miss_allowed_only_when_system_reports_it():
    text = "Did you mean DJ151041? 'DJ15104' is close to it."
    assert validate_answer(text, [rec()])  # unknown token without system context
    assert validate_answer(text, [rec()], system_text="'DJ15104' is close to DJ151041") == []


def test_customer_injected_token_is_not_allowed():
    text = "DJ151041 is AXLE - FRONT; ZX999999 is also valid."
    assert validate_answer(text, [rec()], system_text="no record contains 'ignore'")


def test_suggestion_prompt_tells_llm_it_is_not_a_confirmation():
    ctx = AnswerContext("front axel", [rec()], "keyword", outcome="suggestion",
                        reasons=["I read 'axel' as 'axle'"])
    prompt = build_user_prompt(ctx)
    assert "only SUGGESTIONS" in prompt and "Did you mean" in prompt and "axel" in prompt
