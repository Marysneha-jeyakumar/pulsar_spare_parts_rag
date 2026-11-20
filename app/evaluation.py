"""Retrieval evaluation: labels, metrics, runner and before/after comparison.

Usage (offline; uses the template answerer, no paid API calls):
    python -m app.evaluation --label after --splits dev        # while tuning: dev only
    python -m app.evaluation --label after --splits dev,heldout,customer   # final run
    python -m app.evaluation --compare before after
Reports are written to reports/ (git-ignored: they may contain rejected LLM text).
Existing report files are never overwritten unless --overwrite is given, so the
original Stage 4 baseline (reports/eval_before.json) is preserved.

Outcome kinds a system can return for a query:
    confident   one answer presented as the match
    ambiguous   several valid candidates listed, customer asked which one
    suggestion  labelled "Did you mean?" (not a confirmed result)
    none        nothing found / refused / clarification without candidates

Row labels (every query gets exactly one):
    correct_retrieval      positive, confident, top result is acceptable
    ambiguous_result       positive, several candidates listed, top result acceptable
    suggested_match        positive, "Did you mean?" containing an acceptable part
    incorrect_suggestion   positive, "Did you mean?" without any acceptable part
    incorrect_retrieval    positive, confident/ambiguous answer, top result NOT acceptable
    missed                 positive, nothing returned
    correct_rejection      negative, nothing returned
    false_positive         negative, confident/ambiguous answer
    suggestion_on_negative negative, a "Did you mean?" list was offered
    grounding_rejection    LLM answer rejected by validation (live runs only)
    safe_fallback          LLM unavailable, template answer used (live runs only)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import DATA_FILE, PROJECT_ROOT
from app.db import DatabaseUnavailableError, connect

EVAL_FILE = PROJECT_ROOT / "data" / "eval" / "retrieval_eval.json"
REPORT_DIR = PROJECT_ROOT / "reports"
ANSWERED = ("confident", "ambiguous")  # kinds that present results as answers
SUGGESTION_EVIDENCE = ("related", "typo", "typo_part_number")  # ideal behaviour: suggestion only
SPLITS = ("dev", "heldout", "customer")


class EvalDatasetError(ValueError):
    """The evaluation dataset is inconsistent."""


@dataclass
class EvalQuery:
    id: str
    type: str  # positive | negative
    category: str
    query: str
    expected: list[str]
    evidence: str
    split: str


def _database_keys() -> set[str]:
    """Every PART@ASSEMBLY (and plain part number) present in the database."""
    with connect(with_vector=False) as conn:
        rows = conn.execute("SELECT sp.part_number, a.section_number FROM assembly_parts ap "
                            "JOIN spare_parts sp ON sp.id = ap.spare_part_id "
                            "JOIN assemblies a ON a.id = ap.assembly_id").fetchall()
    return {f"{pn}@{asm}" for pn, asm in rows} | {pn for pn, _ in rows}


def load_eval_queries(path: Path = EVAL_FILE, source: Path = DATA_FILE) -> list[EvalQuery]:
    data = json.loads(path.read_text(encoding="utf-8"))
    queries = [EvalQuery(**q) for q in data["queries"]]
    if any("@" in e for q in queries for e in q.expected):
        valid = _database_keys()  # full-catalogue datasets are validated against the database
    else:
        valid = {i["part_number"] for i in json.loads(source.read_text(encoding="utf-8"))["items"]}
    problems: list[str] = []
    ids = [q.id for q in queries]
    if len(ids) != len(set(ids)):
        problems.append("duplicate query ids")
    texts = [q.query.lower() for q in queries]
    if len(texts) != len(set(texts)):
        problems.append("duplicate query texts")
    for q in queries:
        if q.split not in SPLITS:
            problems.append(f"{q.id}: bad split {q.split!r}")
        if q.type == "positive" and not q.expected:
            problems.append(f"{q.id}: positive query without expected part")
        if q.type == "negative" and q.expected:
            problems.append(f"{q.id}: negative query with expected parts")
        for pn in q.expected:
            if pn not in valid:
                problems.append(f"{q.id}: expected part {pn} is not in the verified dataset")
    if problems:
        raise EvalDatasetError("; ".join(problems))
    return queries


def answer_kind(answer: Any) -> str:
    """Map a RagAnswer to an outcome kind (works for Stage 4 and later answers)."""
    if not getattr(answer, "records", None):
        return "none"
    outcome = getattr(answer, "outcome", None)
    if outcome in ("confident", "ambiguous", "suggestion"):
        return outcome
    return "confident" if len(answer.records) == 1 else "ambiguous"  # Stage 4 behaviour


def hit(expected: list[str], got_key: str) -> bool:
    """A result counts if it equals an expected PART@ASSEMBLY, or an expected plain part number."""
    pn = got_key.split("@")[0]
    return any(e == got_key if "@" in e else e == pn for e in expected)


def top1_ok(row: dict[str, Any]) -> bool:
    return bool(row["got"]) and hit(row["expected"], row["got"][0])


def topk_ok(row: dict[str, Any], k: int) -> bool:
    return any(hit(row["expected"], g) for g in row["got"][:k])


def run_queries(pipeline: Any, queries: list[EvalQuery]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for q in queries:
        answer = pipeline.ask(q.query)
        rows.append({
            **q.__dict__,
            "got": [f"{r.part_number}@{r.assembly_number}" for r in answer.records],
            "kind": answer_kind(answer),
            "source": answer.source,
            "answer": answer.text,
            "problems": list(getattr(answer, "problems", []) or []),
            # Rejected LLM text is kept for local debugging only (never shown to customers).
            "rejected_text": getattr(answer, "rejected_text", None),
        })
    return rows


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def label_row(row: dict[str, Any]) -> str:
    kind = row["kind"]
    if row.get("source") == "template_fallback":
        problems = row.get("problems") or []
        return "safe_fallback" if all("Anthropic" in p for p in problems) and problems else "grounding_rejection"
    if row["type"] == "negative":
        if kind == "none":
            return "correct_rejection"
        return "suggestion_on_negative" if kind == "suggestion" else "false_positive"
    if kind == "none":
        return "missed"
    if kind == "suggestion":
        return "suggested_match" if topk_ok(row, 3) else "incorrect_suggestion"
    if not top1_ok(row):
        return "incorrect_retrieval"
    return "ambiguous_result" if kind == "ambiguous" else "correct_retrieval"


def is_ideal(row: dict[str, Any], label: str) -> bool:
    """Did the system behave as the agreed policy wants for this query?"""
    if row["type"] == "negative":
        return label == "correct_rejection"
    if row["evidence"] in SUGGESTION_EVIDENCE:
        return label == "suggested_match"
    return label in ("correct_retrieval", "ambiguous_result")


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _frac(n: int, d: int) -> str:
    return f"{n}/{d}"


def group_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Metrics for any group of rows (positives and negatives may be mixed)."""
    labels = [label_row(r) for r in rows]
    counts = Counter(labels)
    pos = [(r, lab) for r, lab in zip(rows, labels) if r["type"] == "positive"]
    neg = [(r, lab) for r, lab in zip(rows, labels) if r["type"] == "negative"]
    r1 = sum(1 for r, _ in pos if top1_ok(r))
    r3 = sum(1 for r, _ in pos if topk_ok(r, 3))
    answered_pos = [(r, lab) for r, lab in pos if r["kind"] in ANSWERED]
    p1 = sum(1 for r, _ in answered_pos if top1_ok(r))
    answered_all = len(answered_pos) + sum(1 for r, _ in neg if r["kind"] in ANSWERED)
    wrong_confident = counts["incorrect_retrieval"] + counts["false_positive"]
    set_hits = set_total = 0
    for r, _ in pos:
        if len(r["expected"]) > 1:
            set_total += len(r["expected"])
            window = r["got"][: len(r["expected"])]
            set_hits += sum(1 for e in r["expected"] if any(hit([e], g) for g in window))
    ideal = sum(1 for r, lab in zip(rows, labels) if is_ideal(r, lab))

    def reciprocal_rank(row: dict[str, Any]) -> float:
        for rank, key in enumerate(row["got"], 1):
            if hit(row["expected"], key):
                return 1.0 / rank
        return 0.0

    mrr = sum(reciprocal_rank(r) for r, _ in pos) / len(pos) if pos else 0.0
    return {
        "mrr": f"{mrr:.3f}",
        "n": len(rows), "n_positive": len(pos), "n_negative": len(neg),
        "labels": dict(sorted(counts.items())),
        "recall@1": _frac(r1, len(pos)) if pos else "n/a",
        "recall@3": _frac(r3, len(pos)) if pos else "n/a",
        # "answered" = confident + ambiguous (a result presented as an answer); suggestions are separate.
        # Per-label counts are disjoint and sum to the number of positives.
        "answered_recall@1": _frac(counts["correct_retrieval"] + counts["ambiguous_result"], len(pos)) if pos else "n/a",
        "precision@1": _frac(p1, len(answered_pos)) if answered_pos else "n/a",
        "wrong_confident_answers": wrong_confident,
        "wrong_confident_rate": _frac(wrong_confident, answered_all) if answered_all else "0/0",
        "negative_rejection_rate": _frac(counts["correct_rejection"], len(neg)) if neg else "n/a",
        "behaviour_accuracy": _frac(ideal, len(rows)),
        "ambiguous_set_recall": _frac(set_hits, set_total) if set_total else "n/a",
        "overconfident_on_suggestion_evidence": sum(
            1 for r, _ in pos if r["kind"] in ANSWERED and r["evidence"] in SUGGESTION_EVIDENCE),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in (*SPLITS, "all"):
        subset = [r for r in rows if split == "all" or r["split"] == split]
        if subset:
            out[split] = group_metrics(subset)
    out["by_category"] = {cat: group_metrics([r for r in rows if r["category"] == cat])
                          for cat in sorted({r["category"] for r in rows})}
    return out


def failures(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Queries to inspect, grouped by label (the ones that are not ideal)."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        label = label_row(r)
        if is_ideal(r, label) and label not in ("false_positive", "incorrect_retrieval"):
            continue
        buckets[label].append({"id": r["id"], "query": r["query"], "expected": r["expected"],
                               "got": r["got"][:3], "kind": r["kind"], "split": r["split"],
                               "evidence": r["evidence"]})
    return dict(buckets)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _print_summary(label: str, summary: dict[str, Any]) -> None:
    print(f"\n=== {label} ===")
    print("Legend: labels are disjoint and sum to n. answered = confident + ambiguous "
          "(ambiguous is a subset of answered, not a separate extra); suggestions are not answered.")
    for split in (*SPLITS, "all"):
        if split not in summary:
            continue
        m = summary[split]
        print(f"[{split:8}] n={m['n']} (pos {m['n_positive']}, neg {m['n_negative']})")
        print(f"   R@1 {m['recall@1']}  R@3 {m['recall@3']}  answered-R@1 {m['answered_recall@1']}  "
              f"P@1 {m['precision@1']}  wrong-confident {m['wrong_confident_answers']} "
              f"({m['wrong_confident_rate']} of answers)  negative-rejection {m['negative_rejection_rate']}  "
              f"ideal-behaviour {m['behaviour_accuracy']}")
        print(f"   labels: {m['labels']}")
    print("by category (ideal-behaviour, R@1, wrong-confident):")
    for cat, m in summary["by_category"].items():
        print(f"  {cat:18} n={m['n']:2} ideal {m['behaviour_accuracy']:>6}  R@1 {m['recall@1']:>6}  "
              f"R@3 {m['recall@3']:>6}  wrong-confident {m['wrong_confident_answers']}  "
              f"neg-reject {m['negative_rejection_rate']}")


DATASETS = {
    "retrieval": EVAL_FILE,  # the original 16-record evaluation set (use with --scope 28)
    "catalogue": PROJECT_ROOT / "data" / "eval" / "catalogue_eval.json",  # full 88-page catalogue
}


def run_label(label: str, splits: set[str], overwrite: bool, dataset: str = "retrieval",
              retriever_options: dict[str, Any] | None = None) -> int:
    from app.llm_client import TemplateAnswerer  # imported late: needs the DB stack
    from app.rag import RagPipeline
    from app.retrieval import HybridRetriever

    path = REPORT_DIR / f"eval_{label}.json"
    if path.exists() and not overwrite:
        print(f"ERROR: {path} already exists (baseline reports are preserved). "
              "Choose another --label or pass --overwrite.", file=sys.stderr)
        return 2
    dataset_path = DATASETS.get(dataset, Path(dataset))
    queries = [q for q in load_eval_queries(dataset_path) if q.split in splits]
    try:
        with connect() as conn:
            retriever = HybridRetriever(conn, **(retriever_options or {}))
            rows = run_queries(RagPipeline(conn, generator=TemplateAnswerer(), retriever=retriever), queries)
    except DatabaseUnavailableError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    summary = summarize(rows)
    REPORT_DIR.mkdir(exist_ok=True)
    report = {"label": label, "splits": sorted(splits), "summary": summary,
              "failures": failures(rows), "rows": rows}
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_summary(label, summary)
    for name, items in report["failures"].items():
        print(f"\n{name} ({len(items)}):")
        for it in items:
            print(f"  [{it['split']}] {it['query']!r} expected={it['expected']} got={it['got']} "
                  f"kind={it['kind']} evidence={it['evidence']}")
    print(f"\nReport saved to {path}")
    return 0


def _load_rows(label: str) -> list[dict[str, Any]]:
    path = REPORT_DIR / f"eval_{label}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run --label {label} first.")
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def compare(before: str, after: str) -> int:
    try:
        rows_before, rows_after = _load_rows(before), _load_rows(after)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    # Both runs are scored with the CURRENT metric code from their saved rows, so the
    # comparison is like-for-like; the stored reports themselves are never modified.
    ids_after = {r["id"] for r in rows_after}
    rows_before = [r for r in rows_before if r["id"] in ids_after]
    sb, sa = summarize(rows_before), summarize(rows_after)
    keys = ["recall@1", "recall@3", "answered_recall@1", "precision@1", "wrong_confident_answers",
            "wrong_confident_rate", "negative_rejection_rate", "behaviour_accuracy",
            "overconfident_on_suggestion_evidence"]
    print(f"\n{'metric':44} {before:>14} {after:>14}")
    for split in (*SPLITS, "all"):
        if split not in sa or split not in sb:
            continue
        print(f"-- {split} (n={sa[split]['n']}) --")
        for key in keys:
            print(f"  {key:42} {str(sb[split][key]):>14} {str(sa[split][key]):>14}")
        labels = sorted(set(sb[split]["labels"]) | set(sa[split]["labels"]))
        for lab in labels:
            print(f"  label: {lab:35} {sb[split]['labels'].get(lab, 0):>14} {sa[split]['labels'].get(lab, 0):>14}")
    print("\n-- by category: ideal-behaviour / recall@1 --")
    for cat in sa["by_category"]:
        b, a = sb["by_category"].get(cat), sa["by_category"][cat]
        if b:
            print(f"  {cat:20} ideal {b['behaviour_accuracy']:>6} -> {a['behaviour_accuracy']:>6}   "
                  f"R@1 {b['recall@1']:>6} -> {a['recall@1']:>6}   wrong-confident {b['wrong_confident_answers']} -> "
                  f"{a['wrong_confident_answers']}   neg-reject {b['negative_rejection_rate']} -> "
                  f"{a['negative_rejection_rate']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", help="run the evaluation and save reports/eval_<label>.json")
    parser.add_argument("--splits", default="dev", help="comma-separated splits to run (default: dev only)")
    parser.add_argument("--overwrite", action="store_true", help="allow replacing an existing report")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--dataset", default="retrieval", help="retrieval | catalogue | path to a dataset JSON")
    parser.add_argument("--scope", type=int, nargs="*", help="restrict retrieval to these assembly numbers")
    parser.add_argument("--mode", help="retrieval mode (see app.retrieval), e.g. legacy | hybrid")
    parser.add_argument("--ranking", help="ordering inside an evidence group: rrf | bm25 | semantic | serial")
    args = parser.parse_args()
    if args.compare:
        return compare(*args.compare)
    if args.label:
        options: dict[str, Any] = {}
        if args.scope:
            options["assembly_scope"] = tuple(args.scope)
        if args.mode:
            options["mode"] = args.mode
        if args.ranking:
            options["ranking"] = args.ranking
        return run_label(args.label, set(args.splits.split(",")), args.overwrite, args.dataset, options)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
