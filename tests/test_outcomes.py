"""Confidence, suggestions, ambiguity and modifier-conflict behaviour (live database)."""
from __future__ import annotations

import pytest

from app.query_processor import process_query
from app.retrieval import (
    OUTCOME_AMBIGUOUS,
    OUTCOME_CONFIDENT,
    OUTCOME_NONE,
    OUTCOME_SUGGESTION,
    SEMANTIC_VARIANTS,
    TIER_NEAR_PART_NUMBER,
    TIER_SEMANTIC,
    HybridRetriever,
)


@pytest.fixture()
def search(retriever, profile):
    def run(question: str):
        return retriever.search(process_query(question, *profile))

    return run


def numbers(result) -> list[str]:
    return [p.part_number for p in result.results]


# --- high confidence -----------------------------------------------------------------------
@pytest.mark.parametrize("query, expected", [
    ("front axle", ["DJ151041"]), ("dj151041", ["DJ151041"]), ("Tell me about DJ151041.", ["DJ151041"]),
    ("speed sensor", ["Dh201079"]), ("find the front wheel bearing", ["KPBB6301"]),
    ("what is the part number of the front wheel?", ["56DH2Z9L"]), ("tubeless tire valve", ["DK151026"]),
])
def test_strong_evidence_is_confident(search, query, expected):
    r = search(query)
    assert numbers(r) == expected and r.outcome == OUTCOME_CONFIDENT, query


# --- ambiguity -> ask the customer ---------------------------------------------------------------
@pytest.mark.parametrize("query, expected", [
    ("oil seal", {"DE151008", "30151033"}), ("seal", {"DE151008", "30151033"}),
    ("spacer", {"DS151058", "DE151006"}), ("tyre", {"JF131010", "DK151026"}),
    ("front", {"56DH2Z9L", "DJ151041"}),
])
def test_ties_are_ambiguous_and_list_every_candidate(search, query, expected):
    r = search(query)
    assert set(numbers(r)) == expected and r.outcome == OUTCOME_AMBIGUOUS, query


# --- "Did you mean?" suggestions ------------------------------------------------------------------
@pytest.mark.parametrize("query, expected", [
    ("front axel", ["DJ151041"]), ("bearng", ["KPBB6301"]), ("washr", ["KDAA1222"]),
    ("dics brake", ["JZ131949"]),   # typo-corrected: never confident
    ("lock nut", ["59150003"]), ("air valve", ["DK151026"]),  # unmatched qualifier
    ("speed pickup", ["Dh201079"]), ("odometer drive plate", ["DE151012"]),
])
def test_typos_and_unmatched_qualifiers_are_suggestions(search, query, expected):
    r = search(query)
    assert numbers(r) == expected and r.outcome == OUTCOME_SUGGESTION, query
    assert r.reasons, "a suggestion must say why it is only a suggestion"


def test_engine_oil_seal_is_a_suggestion_not_a_confirmation(search):
    r = search("engine oil seal")
    assert set(numbers(r)) == {"DE151008", "30151033"}
    assert r.outcome == OUTCOME_SUGGESTION and any("engine" in x for x in r.reasons)


def test_incomplete_part_number_is_only_a_suggestion(search):
    for query, expected in (("DJ15104", "DJ151041"), ("LAC0197", "LAC00197")):
        r = search(query)
        assert numbers(r) == [expected] and r.outcome == OUTCOME_SUGGESTION
        assert r.status == TIER_NEAR_PART_NUMBER and expected in r.reasons[0]


def test_typed_part_number_never_silently_replaced(search):
    assert search("DJ151041").outcome == OUTCOME_CONFIDENT  # exact
    assert search("ZZ999999").results == []  # not close to any part number


# --- weak or no evidence -> not found ---------------------------------------------------------------
@pytest.mark.parametrize("query", [
    "engine piston", "how is the weather today?", "what is the capital of France?", "tell me a joke",
    "chain sprocket", "brake pads", "gearbox", "headlight bulb", "spark plug", "side mirror", "battery",
])
def test_no_lexical_evidence_means_not_found(search, query):
    r = search(query)
    assert r.results == [] and r.outcome == OUTCOME_NONE, query


def test_weak_semantic_evidence_never_creates_a_result(search):
    r = search("the thing that stops the bike")
    assert r.results == [] and r.semantic_candidates, "semantic scores exist for debugging only"
    assert all(p.tier != TIER_SEMANTIC for p in r.results)


def test_exact_part_number_outranks_everything(search):
    r = search("seal DJ151041 oil")
    assert numbers(r) == ["DJ151041"] and r.status == "exact_part_number"


# --- modifier conflicts ---------------------------------------------------------------------------------
@pytest.mark.parametrize("query, asked", [
    ("rear axle", "rear"), ("rear wheel", "rear"), ("rear wheel bearing", "rear"),
    ("rear tyre", "rear"), ("rear disc brake", "rear"), ("back wheel", "back"),
    ("external circlip", "external"),
])
def test_contradicting_modifier_prevents_any_match(search, query, asked):
    r = search(query)
    assert r.results == [] and r.outcome == OUTCOME_NONE, query
    assert any(pair[0] == asked for pair in r.conflicts), query


def test_modifier_conflict_beats_exact_part_number(search):
    r = search("rear axle DJ151041")
    assert r.results == [] and r.conflicts


def test_matching_modifier_is_not_a_conflict(search):
    assert numbers(search("front axle")) == ["DJ151041"]
    assert numbers(search("front wheel bearing")) == ["KPBB6301"]
    assert numbers(search("internal circlip")) == ["KEBB3515"]


# --- related synonyms are never confident ---------------------------------------------------------------------
@pytest.mark.parametrize("query", ["snap ring", "retaining ring", "wheel rim", "front spindle",
                                   "screw for the brake disc", "collar", "tyre valve", "tire valve",
                                   "rotor", "speedo"])
def test_related_synonyms_never_create_confident_matches(search, query):
    r = search(query)
    assert r.outcome != OUTCOME_CONFIDENT, query


# --- semantic plumbing ----------------------------------------------------------------------------------------
def test_centered_scores_are_valid_but_do_not_change_decisions(conn, profile):
    plain = HybridRetriever(conn)
    centered = HybridRetriever(conn, semantic_variant="centered")
    scores = centered.semantic_scores("front axle", centered=True)
    assert len(scores) == 16 and all(-1.0001 <= v <= 1.0001 for v in scores.values())
    for query in ("front axle", "oil seal", "bearng", "rear axle", "engine piston"):
        a = process_query(query, *profile)
        ra, rb = plain.search(a), centered.search(a)
        assert [p.part_number for p in ra.results] == [p.part_number for p in rb.results]
        assert ra.outcome == rb.outcome


def test_invalid_semantic_variant_rejected(conn):
    assert "centered" in SEMANTIC_VARIANTS
    with pytest.raises(ValueError):
        HybridRetriever(conn, semantic_variant="magic")


def test_semantic_suggestions_are_disabled_by_default(retriever):
    assert retriever.semantic_accept_gap is None
