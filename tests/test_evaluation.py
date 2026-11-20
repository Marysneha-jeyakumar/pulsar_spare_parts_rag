"""Evaluation labels, metrics and report safety (pure; no database)."""
import hashlib
import json

import pytest

from app import evaluation
from app.evaluation import REPORT_DIR, group_metrics, is_ideal, label_row, summarize


def row(type_="positive", expected=("A",), got=(), kind="none", evidence="exact", category="c",
        split="dev", source="template", problems=()):
    return {"id": "x", "type": type_, "category": category, "query": "q", "expected": list(expected),
            "got": list(got), "kind": kind, "evidence": evidence, "split": split, "source": source,
            "problems": list(problems), "rejected_text": None}


@pytest.mark.parametrize("r, label", [
    (row(got=["A"], kind="confident"), "correct_retrieval"),
    (row(got=["A", "B"], kind="ambiguous", expected=["A", "B"]), "ambiguous_result"),
    (row(got=["A"], kind="suggestion"), "suggested_match"),
    (row(got=["B"], kind="suggestion"), "incorrect_suggestion"),
    (row(got=["B"], kind="confident"), "incorrect_retrieval"),
    (row(got=["B", "A"], kind="ambiguous"), "incorrect_retrieval"),
    (row(kind="none"), "missed"),
    (row("negative", expected=(), kind="none"), "correct_rejection"),
    (row("negative", expected=(), got=["B"], kind="confident"), "false_positive"),
    (row("negative", expected=(), got=["B"], kind="suggestion"), "suggestion_on_negative"),
    (row(got=["A"], kind="confident", source="template_fallback", problems=["number not supported: 7"]),
     "grounding_rejection"),
    (row(got=["A"], kind="confident", source="template_fallback",
         problems=["Anthropic call failed: APIConnectionError"]), "safe_fallback"),
])
def test_every_row_gets_exactly_one_label(r, label):
    assert label_row(r) == label


def test_ideal_behaviour_depends_on_evidence():
    confident = row(got=["A"], kind="confident")
    suggestion = row(got=["A"], kind="suggestion")
    assert is_ideal(confident, label_row(confident))
    assert not is_ideal(suggestion, label_row(suggestion))  # exact wording -> should be confident
    typo_sug = row(got=["A"], kind="suggestion", evidence="typo")
    typo_conf = row(got=["A"], kind="confident", evidence="typo")
    assert is_ideal(typo_sug, label_row(typo_sug))
    assert not is_ideal(typo_conf, label_row(typo_conf))  # over-confident on a typo
    neg_ok = row("negative", expected=(), kind="none")
    assert is_ideal(neg_ok, label_row(neg_ok))


def test_metrics_values():
    rows = [
        row(got=["A"], kind="confident"),
        row(got=["B"], kind="confident"),                      # wrong confident
        row(got=["A"], kind="suggestion", evidence="typo"),
        row(kind="none"),
        row("negative", expected=(), kind="none"),
        row("negative", expected=(), got=["A"], kind="confident"),  # false positive
    ]
    m = group_metrics(rows)
    assert m["recall@1"] == "2/4" and m["recall@3"] == "2/4"
    assert m["precision@1"] == "1/2"
    assert m["wrong_confident_answers"] == 2 and m["wrong_confident_rate"] == "2/3"
    assert m["negative_rejection_rate"] == "1/2"
    assert m["labels"]["suggested_match"] == 1 and m["labels"]["missed"] == 1


def test_summary_has_split_and_category_views():
    rows = [row(got=["A"], kind="confident", category="x", split="dev"),
            row(got=["A"], kind="confident", category="y", split="heldout")]
    s = summarize(rows)
    assert {"dev", "heldout", "all", "by_category"} <= set(s) and set(s["by_category"]) == {"x", "y"}


def test_existing_report_is_not_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "REPORT_DIR", tmp_path)
    existing = tmp_path / "eval_before.json"
    existing.write_text("ORIGINAL", encoding="utf-8")
    assert evaluation.run_label("before", {"dev"}, overwrite=False) == 2
    assert existing.read_text(encoding="utf-8") == "ORIGINAL"


def test_compare_does_not_modify_saved_reports():
    path = REPORT_DIR / "eval_before.json"
    if not path.exists():
        pytest.skip("baseline report not present")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    evaluation.compare("before", "before")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_baseline_report_is_stage4_output():
    path = REPORT_DIR / "eval_before.json"
    if not path.exists():
        pytest.skip("baseline report not present")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["label"] == "before" and len(data["rows"]) == 103
