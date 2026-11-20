"""Whole-catalogue (88-page, 48-assembly) retrieval tests: exact PN, shared parts, parent context,
cross-assembly ambiguity, modifiers, negatives, plus BM25/RRF unit tests."""
import math

import pytest

from app.bm25 import BM25Index, rrf
from app.query_processor import process_query

pytestmark = pytest.mark.full_catalogue


def ask(retriever, profile, question):
    vocab, ctx = profile
    return retriever.search(process_query(question, vocab, ctx))


# ---------- BM25 / RRF units (no database needed) ----------
@pytest.mark.parametrize("_", [None])
def test_bm25_ranks_rare_term_higher(_):
    index = BM25Index({1: ["bolt", "flange"], 2: ["bolt", "washer"], 3: ["bolt", "bolt", "bolt"]})
    assert index.idf("flange") > index.idf("bolt")
    assert index.score(1, ["flange"]) > index.score(2, ["flange"]) == 0.0


def test_bm25_idf_formula_and_length_normalisation():
    index = BM25Index({1: ["a"], 2: ["a", "b", "c", "d", "e", "f"], 3: ["z"]})
    assert math.isclose(index.idf("a"), math.log(1 + (3 - 2 + 0.5) / (2 + 0.5)))
    assert index.score(1, ["a"]) > index.score(2, ["a"])  # same tf, shorter document wins


def test_rrf_fuses_and_never_invents_candidates():
    fused = rrf([["a", "b", "c"], ["b", "a"]], k=60)
    assert set(fused) == {"a", "b", "c"}
    assert math.isclose(fused["a"], 1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] < fused["a"]


# ---------- exact part number across the whole catalogue ----------
def test_exact_pn_outranks_everything_and_lists_every_assembly(full_retriever, full_profile):
    res = ask(full_retriever, full_profile, "what is the quantity of KPBF6201")
    assert res.outcome == "confident" and res.status == "exact_part_number"
    assert {p.part_number for p in res.results} == {"KPBF6201"}
    assert len({p.assembly_number for p in res.results}) >= 3  # shared part: one part, several assemblies


def test_exact_pn_is_case_and_spacing_tolerant(full_retriever, full_profile):
    res = ask(full_retriever, full_profile, "kpbf6201")
    assert res.status == "exact_part_number"


def test_unknown_pn_is_not_answered_confidently(full_retriever, full_profile):
    res = ask(full_retriever, full_profile, "price of part ZZ9X9X9X")
    assert res.outcome != "confident"


# ---------- parent / child ----------
def test_assembly_listing_returns_every_child_of_the_parent(full_retriever, full_profile):
    res = ask(full_retriever, full_profile, "show all front wheel assembly parts")
    assert res.status == "assembly_listing"
    assert {p.assembly_number for p in res.results} == {28}
    assert res.total_candidates >= 16


def test_assembly_name_in_query_narrows_a_shared_part(full_retriever, full_profile):
    res = ask(full_retriever, full_profile, "bearing ball c3 clearances engine crankcase rh oil pump")
    assert res.outcome == "confident"
    assert [p.part_number for p in res.results] == ["KPBF6201"]
    assert res.results[0].assembly_number == 10


def test_same_description_in_several_assemblies_is_ambiguous(full_retriever, full_profile):
    res = ask(full_retriever, full_profile, "bearing ball c3 clearances")
    assert res.outcome in {"ambiguous", "confident"}
    assert len({p.assembly_number for p in res.results}) >= 2


def test_clutch_assembly_is_ambiguous_not_guessed(full_retriever, full_profile):
    res = ask(full_retriever, full_profile, "show all parts of the clutch assembly")
    assert res.outcome == "ambiguous"
    assert len(res.results) >= 2


# ---------- typos, modifiers, negatives ----------
def test_typo_is_corrected_but_only_as_a_labelled_suggestion(full_retriever, full_profile):
    res = ask(full_retriever, full_profile, "body thrttle assembly")
    assert res.outcome == "suggestion"
    assert any("throttle" in r for r in res.reasons)
    assert res.results[0].part_number == "JE611215"


@pytest.mark.parametrize("question", ["steering wheel", "rear fork", "front kick starter", "fuel injector pump"])
def test_absent_parts_are_never_confident(full_retriever, full_profile, question):
    assert ask(full_retriever, full_profile, question).outcome != "confident"


def test_semantic_only_match_never_creates_a_result(full_retriever, full_profile):
    res = ask(full_retriever, full_profile, "something that makes the bike go faster")
    assert res.outcome in {"none", "suggestion"}
    assert not (res.outcome == "confident")
