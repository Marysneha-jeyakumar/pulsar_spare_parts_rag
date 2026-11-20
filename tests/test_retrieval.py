"""Retrieval tests against the live Stage 3 database (skipped if unreachable)."""
from __future__ import annotations

import json
import math

import pytest

from app import embeddings
from app.config import DATA_FILE
from app.query_processor import process_query
from app.retrieval import (
    TIER_ASSEMBLY_LISTING,
    TIER_EXACT_DESCRIPTION,
    TIER_EXACT_PART_NUMBER,
    TIER_KEYWORD,
)


@pytest.fixture()
def search(retriever, profile):
    def run(question: str):
        return retriever.search(process_query(question, *profile))

    return run


def numbers(result) -> list[str]:
    return [p.part_number for p in result.results]


# --- the ten required scenarios ------------------------------------------------
def test_front_axle_part_number(search):
    r = search("What is the front axle part number?")
    assert numbers(r) == ["DJ151041"]


def test_tell_me_about_part_number(search):
    r = search("Tell me about DJ151041.")
    assert numbers(r) == ["DJ151041"]
    assert r.results[0].description == "AXLE - FRONT"
    assert r.status == TIER_EXACT_PART_NUMBER


def test_quantity_of_lac00197(search):
    r = search("What is the quantity of LAC00197?")
    assert numbers(r) == ["LAC00197"] and r.results[0].quantity == 3


def test_speed_sensor_keeps_original_case(search):
    r = search("What is the speed sensor part number?")
    assert numbers(r) == ["Dh201079"]


def test_front_wheel_bearing(search):
    assert numbers(search("Find the front wheel bearing.")) == ["KPBB6301"]


def test_front_wheel(search):
    assert numbers(search("What is the part number of the front wheel?")) == ["56DH2Z9L"]


def test_page_of_front_axle(search):
    r = search("Which page contains the front axle?")
    assert numbers(r) == ["DJ151041"] and r.results[0].source_pdf_page == 49


def test_show_all_assembly_parts(search):
    r = search("Show all front wheel assembly parts.")
    assert len(r.results) == 16 and r.status == TIER_ASSEMBLY_LISTING
    assert sum(p.quantity for p in r.results) == 18


def test_oil_seal_returns_both(search):
    assert sorted(numbers(search("Find the oil seal."))) == ["30151033", "DE151008"]


def test_engine_piston_not_found(search):
    r = search("Do you have an engine piston?")
    assert r.results == [] and r.status == "none"


# --- exact search -----------------------------------------------------------------
@pytest.mark.parametrize("query", ["dj151041", "DJ151041", "Dj151041", "dj-151041", "dj 151041"])
def test_part_number_case_and_format_insensitive(search, query):
    r = search(query)
    assert numbers(r) == ["DJ151041"] and r.status == TIER_EXACT_PART_NUMBER


@pytest.mark.parametrize("query", ["Dh201079", "DH201079", "dh201079", "dh-201079"])
def test_dh201079_variants_return_original_case(search, query):
    assert numbers(search(query)) == ["Dh201079"]


def test_exact_part_number_beats_keywords(search):
    r = search("front axle DE151008")
    assert numbers(r) == ["DE151008"] and r.status == TIER_EXACT_PART_NUMBER


def test_exact_description(search):
    r = search("SEAL - OIL")
    assert r.status == TIER_EXACT_DESCRIPTION
    assert sorted(numbers(r)) == ["30151033", "DE151008"]


# --- keyword / typo tolerance ---------------------------------------------------------
@pytest.mark.parametrize(
    "query, expected",
    [
        ("front axel", "DJ151041"),
        ("bearng", "KPBB6301"),
        ("speed sensr", "Dh201079"),
        ("tire", None),  # synonym: matches both tyre records
        ("sensor", "Dh201079"),
        ("washr", "KDAA1222"),
        ("circlip", "KEBB3515"),
        ("brake rotor", "JZ131949"),
    ],
)
def test_misspelled_or_incomplete_queries(search, query, expected):
    r = search(query)
    assert r.results, f"no result for {query!r}"
    if expected:
        assert numbers(r) == [expected]
    else:
        assert sorted(numbers(r)) == ["DK151026", "JF131010"]


def test_ambiguous_description_returns_all_candidates(search):
    r = search("spacer")
    assert numbers(r)[0] == "DS151058"  # exact description first
    assert set(numbers(r)) == {"DS151058", "DE151006"}


def test_partial_match_reports_unmatched_terms(search):
    r = search("engine oil seal")
    assert sorted(numbers(r)) == ["30151033", "DE151008"]
    assert r.unmatched_terms == ["engine"]


@pytest.mark.parametrize(
    "query",
    ["what is the capital of France?", "tell me a joke", "headlight bulb", "clutch cable",
     "gearbox", "brake pads", "the thing that stops the bike"],
)
def test_unrelated_or_missing_parts_return_nothing(search, query):
    assert search(query).results == [], query


# --- metadata and ranking --------------------------------------------------------------
def test_metadata_matches_source_json(search):
    source = {i["part_number"]: i for i in json.loads(DATA_FILE.read_text("utf-8"))["items"]}
    results = search("Show all front wheel assembly parts.").results
    assert len(results) == 16
    for p in results:
        s = source[p.part_number]
        assert (p.description, p.quantity, p.diagram_reference, p.source_pdf_page) == (
            s["description"], s["quantity"], s["diagram_callout_number"], s["source_pdf_page"])
        assert (p.model_name, p.model_code) == ("Pulsar N-125", "00JZF7ZZ")
        assert (p.assembly_name, p.assembly_number) == ("Front Wheel Assembly - Disc Brake", 28)


def test_similarity_attached_for_debugging(search):
    r = search("front axle")
    assert all(p.similarity is not None and 0.0 < p.similarity <= 1.0 for p in r.results)
    assert len(r.semantic_candidates) == 5


def test_results_ordered_by_tier(search):
    r = search("spacer")
    tiers = [p.tier for p in r.results]
    assert tiers == [TIER_EXACT_DESCRIPTION, TIER_KEYWORD]


# --- semantic search ---------------------------------------------------------------------
def test_query_embedding_uses_query_prefix_and_is_normalized(monkeypatch):
    seen: list[str] = []

    class FakeModel:
        def encode(self, text, **kwargs):
            import numpy as np
            seen.append(text)
            assert kwargs["normalize_embeddings"] is True
            return np.ones(384, dtype="float32") / math.sqrt(384)

    monkeypatch.setattr(embeddings, "get_model", lambda: FakeModel())
    vec = embeddings.embed_query("front axle")
    assert seen == ["query: front axle"] and len(vec) == 384
    assert abs(math.sqrt(sum(x * x for x in vec)) - 1.0) < 1e-5


def test_real_query_embedding_is_384d_and_normalized():
    vec = embeddings.embed_query("front axle")
    assert len(vec) == 384
    assert abs(math.sqrt(sum(x * x for x in vec)) - 1.0) < 1e-4


def test_semantic_ranking_finds_relevant_record(retriever):
    scores = retriever.semantic_scores("axle of the front wheel")
    best = max(scores, key=scores.get)
    row = retriever.conn.execute(
        "SELECT sp.part_number FROM assembly_parts ap JOIN spare_parts sp ON sp.id = ap.spare_part_id "
        "WHERE ap.id = %s", (best,)).fetchone()
    assert row[0] == "DJ151041"
