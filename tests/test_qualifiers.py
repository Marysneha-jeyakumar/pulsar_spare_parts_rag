"""Missing-qualifier protection: the catalogue is silent about left/right etc."""
import pytest

from app.query_processor import process_query, unspecified_qualifiers
from app.retrieval import OUTCOME_CONFIDENT, OUTCOME_NONE, OUTCOME_SUGGESTION

AXLE = "AXLE - FRONT Front Wheel Assembly - Disc Brake Pulsar N-125"


# --- pure ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("query, record, expected", [
    ("i need the left axle", AXLE, [("left", "left/right")]),
    ("right axle", AXLE, [("right", "left/right")]),
    ("upper circlip", "CIRCLIP INTERNAL", [("upper", "upper/lower")]),
    ("outer ring", "RING", [("outer", "inner/outer")]),
    ("internal bolt", "BOLT SOCKET STEP M10X1.5", [("internal", "internal/external")]),
    ("left and upper arm", "ARM", [("left", "left/right"), ("upper", "upper/lower")]),
])
def test_silent_qualifier_is_reported(query, record, expected):
    assert unspecified_qualifiers(query, record) == expected


@pytest.mark.parametrize("query, record", [
    ("front axle", AXLE),                       # record states front
    ("internal circlip", "CIRCLIP INTERNAL"),   # record states internal
    ("axle", AXLE),                             # no qualifier asked
    ("left mirror", "MIRROR LEFT"),             # record states left
    ("left mirror", "MIRROR RIGHT"),            # states the opposite: a conflict, not a silent case
])
def test_stated_or_absent_qualifier_is_not_reported(query, record):
    assert unspecified_qualifiers(query, record) == []


# --- retrieval ----------------------------------------------------------------------------------
@pytest.fixture()
def search(retriever, profile):
    def run(question: str):
        return retriever.search(process_query(question, *profile))

    return run


def test_left_axle_is_never_a_confident_match(search):
    r = search("I need the left axle.")
    assert [p.part_number for p in r.results] == ["DJ151041"]
    assert r.outcome == OUTCOME_SUGGESTION
    assert r.unsupported_qualifiers == [("left", "left/right")]
    assert any("left/right" in x for x in r.reasons)
    assert not any("no record contains 'left'" in x for x in r.reasons)


@pytest.mark.parametrize("query", ["right axle", "left front axle", "left axle DJ151041", "upper circlip",
                                   "inner tube valve"])
def test_other_unsupported_qualifiers_are_not_confident(search, query):
    r = search(query)
    assert r.results and r.outcome == OUTCOME_SUGGESTION and r.unsupported_qualifiers, query


def test_ambiguous_candidates_with_silent_qualifier_become_a_suggestion(search):
    r = search("right tyre")
    assert {p.part_number for p in r.results} == {"JF131010", "DK151026"}
    assert r.outcome == OUTCOME_SUGGESTION


def test_stated_qualifiers_keep_confident_answers(search):
    assert search("front axle").outcome == OUTCOME_CONFIDENT
    assert search("internal circlip").outcome == OUTCOME_CONFIDENT
    assert search("front wheel bearing").outcome == OUTCOME_CONFIDENT


def test_conflict_protection_still_wins(search):
    for query in ("rear axle", "rear wheel", "external circlip", "rear axle DJ151041"):
        r = search(query)
        assert r.results == [] and r.outcome == OUTCOME_NONE and r.conflicts, query
        assert not r.unsupported_qualifiers


# --- answers --------------------------------------------------------------------------------------
def test_left_axle_answer_explains_and_does_not_recommend(pipeline):
    a = pipeline.ask("I need the left axle.")
    assert a.outcome == "suggestion"
    assert "does not give left/right information" in a.text
    assert "not a confirmed match" in a.text and 'your "left" requirement' in a.text
    assert "Did you mean" not in a.text and "is a left" not in a.text.lower()
    assert "DJ151041" in a.text  # shown only as the closest listed entry, from PostgreSQL
    assert a.problems == []


def test_qualifier_note_reaches_the_llm_prompt():
    from app.llm_client import AnswerContext, build_user_prompt
    from tests.test_grounding import rec

    ctx = AnswerContext("left axle", [rec()], "keyword", outcome="suggestion",
                        unsupported_qualifiers=[("left", "left/right")])
    prompt = build_user_prompt(ctx)
    assert "no left/right information" in prompt and "do NOT present the record as a left part" in prompt
