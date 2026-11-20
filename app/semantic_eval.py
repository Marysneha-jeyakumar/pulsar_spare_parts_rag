"""Semantic-search experiment: raw cosine (Stage 4) vs cleaned query + corpus centering.

Question answered: can semantic similarity ALONE safely offer a "Did you mean?" for
queries that the lexical evidence (exact / keyword / typo / near part number) could
not answer? "Safely" means: zero wrong or false suggestions on the tuning data.

Discipline:
  * Development: `python -m app.semantic_eval --lexical <label>` uses ONLY the dev split.
  * Final: `python -m app.semantic_eval --lexical <label> --final VARIANT --gap X`
    scores the single chosen variant/gap on heldout (+customer) data, once.
<label> names a saved lexical run (reports/eval_<label>.json) of the SAME code with
semantic suggestions disabled, so only its "nothing found" queries are candidates.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from typing import Any

from app.db import connect
from app.evaluation import REPORT_DIR, load_eval_queries
from app.query_processor import modifier_conflicts, process_query
from app.retrieval import HybridRetriever

VARIANTS = {
    # name: (cleaned query?, centered?)
    "raw": (False, False),             # Stage 4: original question, plain cosine
    "cleaned": (True, False),          # cleaned query, plain cosine
    "centered_raw": (False, True),     # original question, corpus-centered cosine
    "centered": (True, True),          # proposed: cleaned query + corpus-centered cosine
}


def _score_query(retriever: HybridRetriever, analysis: Any, variant: str) -> list[tuple[int, float]]:
    cleaned, centered = VARIANTS[variant]
    text = (" ".join(analysis.search_terms) or analysis.original) if cleaned else analysis.original
    scores = retriever.semantic_scores(text, centered=centered)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def _evaluate(split_names: set[str], lexical_label: str, variants: list[str]) -> dict[str, Any]:
    path = REPORT_DIR / f"eval_{lexical_label}.json"
    lexical = {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))["rows"]}
    queries = [q for q in load_eval_queries() if q.split in split_names]
    out: dict[str, Any] = {v: {"ranked": [], "candidates": []} for v in variants}
    with connect() as conn:
        retriever = HybridRetriever(conn)
        vocab, ctx = retriever.catalogue_profile()
        pn_by_id = dict(conn.execute(
            "SELECT ap.id, sp.part_number FROM assembly_parts ap JOIN spare_parts sp ON sp.id = ap.spare_part_id"
        ).fetchall())
        text_by_id = {r[0]: " ".join(map(str, r[1:])) for r in conn.execute(
            "SELECT ap.id, sp.description, a.assembly_name, vm.model_name FROM assembly_parts ap "
            "JOIN spare_parts sp ON sp.id = ap.spare_part_id JOIN assemblies a ON a.id = ap.assembly_id "
            "JOIN vehicle_models vm ON vm.id = a.model_id").fetchall()}
        for q in queries:
            analysis = process_query(q.query, vocab, ctx)
            if analysis.other_model or not analysis.has_search_signal:
                continue  # these never reach retrieval
            for variant in variants:
                ranked = _score_query(retriever, analysis, variant)
                top1, top2 = ranked[0], ranked[1]
                top3 = [pn_by_id[i] for i, _ in ranked[:3]]
                gap = top1[1] - top2[1]
                if q.type == "positive":
                    out[variant]["ranked"].append({
                        "id": q.id, "r1": top3[0] in q.expected, "r3": bool(set(top3) & set(q.expected))})
                if lexical[q.id]["got"]:
                    continue  # lexical evidence already answered or suggested
                conflict = bool(modifier_conflicts(analysis.normalized, text_by_id[top1[0]]))
                out[variant]["candidates"].append({
                    "id": q.id, "query": q.query, "type": q.type, "gap": gap, "top1": top3[0],
                    "correct": q.type == "positive" and top3[0] in q.expected, "blocked_by_modifier": conflict})
    return out


def _accept(c: dict[str, Any], gap: float) -> bool:
    return c["gap"] >= gap and not c["blocked_by_modifier"]


def _summarize_variant(name: str, data: dict[str, Any]) -> float | None:
    ranked, cands = data["ranked"], data["candidates"]
    n = len(ranked)
    print(f"\n[{name}] semantic-only ranking over {n} positives reaching retrieval: "
          f"R@1 {sum(r['r1'] for r in ranked)}/{n}  R@3 {sum(r['r3'] for r in ranked)}/{n}")
    pos = [c for c in cands if c["type"] == "positive"]
    neg = [c for c in cands if c["type"] == "negative" and not c["blocked_by_modifier"]]
    print(f"   lexically unanswered: {len(pos)} positives, {len(neg)} negatives (+{len(cands) - len(pos) - len(neg)} "
          "negatives blocked by a modifier conflict)")
    if pos:
        print("   positives top-1 gap:", ", ".join(f"{c['query']!r}={c['gap']:.3f}{'' if c['correct'] else '(WRONG)'}" for c in pos))
    if neg:
        gaps = sorted(c["gap"] for c in neg)
        print(f"   negatives top-1 gap: min {gaps[0]:.3f} median {statistics.median(gaps):.3f} max {gaps[-1]:.3f}")
    # Smallest gap that accepts no wrong/false suggestion on this data.
    grid = sorted({c["gap"] for c in cands})
    safe = [g for g in grid if not any(_accept(c, g) and not c["correct"] for c in cands)]
    if not safe:
        print("   no gap threshold yields zero wrong/false suggestions -> semantic suggestions NOT justified")
        return None
    gap = min(safe)
    accepted_ok = sum(_accept(c, gap) and c["correct"] for c in pos)
    print(f"   safest gap on this data: {gap:.3f} -> correct rescues {accepted_ok}/{len(pos)}, "
          "wrong/false suggestions 0")
    return gap


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lexical", required=True, help="label of a saved lexical-only run")
    parser.add_argument("--final", choices=list(VARIANTS), help="score ONE chosen variant on heldout/customer")
    parser.add_argument("--gap", type=float, help="gap threshold for --final")
    args = parser.parse_args()
    try:
        if args.final:
            if args.gap is None:
                parser.error("--final needs --gap")
            data = _evaluate({"heldout", "customer"}, args.lexical, [args.final])[args.final]
            cands = data["candidates"]
            accepted = [c for c in cands if _accept(c, args.gap)]
            good = [c for c in accepted if c["correct"]]
            bad = [c for c in accepted if not c["correct"]]
            print(f"FINAL (heldout) variant={args.final} gap>={args.gap}: lexically unanswered {len(cands)}; "
                  f"semantic suggestions {len(accepted)} (correct {len(good)}, WRONG/FALSE {len(bad)})")
            for c in bad:
                print("   wrong/false:", c["query"], "->", c["top1"], f"gap {c['gap']:.3f}")
            return 0
        results = _evaluate({"dev"}, args.lexical, list(VARIANTS))
        for name in VARIANTS:
            _summarize_variant(name, results[name])
        return 0
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
