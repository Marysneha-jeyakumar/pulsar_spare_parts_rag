"""Integrity tests for the retrieval evaluation set (no database needed)."""
import json
from collections import Counter

from app.config import DATA_FILE
from app.evaluation import EVAL_FILE, load_eval_queries


def test_dataset_loads_and_is_consistent():
    queries = load_eval_queries()  # raises on duplicates / unknown part numbers
    assert 80 <= sum(q.type == "positive" for q in queries) <= 90
    assert sum(q.type == "negative" for q in queries) == 20


def test_both_splits_have_every_category():
    queries = load_eval_queries()
    cats = {(q.category, q.split) for q in queries}
    for category in {q.category for q in queries}:
        assert (category, "dev") in cats and (category, "heldout") in cats, category


def test_expected_parts_exist_in_verified_dataset():
    valid = {i["part_number"] for i in json.loads(DATA_FILE.read_text("utf-8"))["items"]}
    for q in load_eval_queries():
        assert set(q.expected) <= valid


def test_original_part_number_case_preserved_in_expected():
    expected = {pn for q in load_eval_queries() for pn in q.expected}
    assert "Dh201079" in expected and "DH201079" not in expected


def test_split_sizes_roughly_balanced():
    counts = Counter(q.split for q in load_eval_queries())
    assert abs(counts["dev"] - counts["heldout"]) <= 6


def test_eval_file_is_not_the_verified_dataset():
    assert EVAL_FILE != DATA_FILE
