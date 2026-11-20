"""Build data/eval/catalogue_eval.json from the verified database (deterministic; no randomness).

Every expected answer is derived from real database rows, never typed by hand. Splits are fixed here,
before any retrieval tuning: inside each category queries alternate dev, heldout, dev, heldout, ...

Run:  python scripts/build_catalogue_eval.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.db import connect  # noqa: E402
from app.query_processor import normalize_phrase  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data" / "eval" / "catalogue_eval.json"


def load_rows():
    with connect(with_vector=False) as conn:
        return conn.execute(
            "SELECT a.section_number, a.assembly_name, sp.part_number, sp.description, ap.quantity, ap.serial_number "
            "FROM assembly_parts ap JOIN spare_parts sp ON sp.id = ap.spare_part_id "
            "JOIN assemblies a ON a.id = ap.assembly_id ORDER BY a.section_number, ap.serial_number").fetchall()


def main() -> None:
    rows = load_rows()
    R = [dict(asm=r[0], asm_name=r[1], pn=r[2], desc=r[3], qty=r[4], serial=r[5]) for r in rows]
    for r in R:
        r["tokens"] = set(normalize_phrase(r["desc"]).split())
        r["key"] = f"{r['pn']}@{r['asm']}"
    by_pn = defaultdict(list)
    by_desc = defaultdict(list)
    for r in R:
        by_pn[r["pn"].upper()].append(r)
        by_desc[normalize_phrase(r["desc"])].append(r)
    vocab = {t for r in R for t in r["tokens"]}

    def having(*tokens):  # rows whose description contains every token
        return [r for r in R if set(tokens) <= r["tokens"]]

    queries: list[dict] = []

    def add(category, query, expected, evidence="exact", qtype="positive"):
        keys = sorted({r["key"] for r in expected}) if qtype == "positive" else []
        queries.append({"category": category, "type": qtype, "query": query, "expected": keys,
                        "evidence": evidence if qtype == "positive" else "none"})

    # A. exact part numbers (unique parts, spread over assemblies)
    forms = ["{lower}", "tell me about {PN}", "what is {PN}?", "part {PN}"]
    seen_asm, n = set(), 0
    for r in R:
        if r["asm"] in seen_asm or len(by_pn[r["pn"].upper()]) != 1 or r["asm"] == 28:
            continue
        seen_asm.add(r["asm"])
        add("exact_part_number", forms[n % 4].format(lower=r["pn"].lower(), PN=r["pn"]), [r])
        n += 1
        if n == 20:
            break
    # B. shared parts: the same part number in several assemblies -> every assembly must be reported
    shared = [rs for rs in by_pn.values() if len({x["asm"] for x in rs}) > 1]
    for i, rs in enumerate(shared[:10]):
        add("shared_part", rs[0]["pn"].lower() if i % 2 else f"tell me about {rs[0]['pn']}", rs)
    # C. unique descriptions with at least two words, in assemblies other than 28
    uniq = [rs[0] for d, rs in by_desc.items() if len(rs) == 1 and len(d.split()) >= 2 and rs[0]["asm"] != 28
            and not re.search(r"\d{3,}", d)]
    step = max(len(uniq) // 20, 1)
    for r in uniq[::step][:20]:
        add("unique_description", normalize_phrase(r["desc"]), [r])
    # D. repeated description made unique by naming the assembly
    d_added = 0
    for d, rs in by_desc.items():
        if d_added >= 12:
            break
        if len(rs) < 3 or len(d.split()) > 4:
            continue
        for r in rs:
            same = [x for x in R if x["asm"] == r["asm"] and set(d.split()) <= x["tokens"]]
            if len(same) == 1 and r["asm"] != 28:
                name_words = " ".join(w for w in normalize_phrase(r["asm_name"]).split()
                                      if w not in {"assembly", "assly", "and"})
                add("assembly_context", f"{d} {name_words}", [r])
                d_added += 1
                break
    # E. very repeated descriptions: ambiguous, any listed row is acceptable
    for d in ["bolt flanged m6x1", "washer plain", "washer plain small", "damper", "grommet", "nut hex flanged",
              "ring o", "spacer"]:
        add("repeated_description", d, by_desc[d] if d in by_desc else having(*d.split()))
    # F. synonyms (approved dictionary): expected = rows containing the catalogue words
    for query, evidence, tokens in [
        ("tire", "equivalent", ("tyre",)), ("tubeless tire valve", "equivalent", ("valve", "tubeless", "tyre")),
        ("brake rotor", "equivalent", ("disc", "brake")), ("snap ring", "related", ("circlip",)),
        ("retaining ring", "related", ("circlip",)), ("grease seal", "related", ("oil", "seal")),
        ("collar", "related", ("spacer",)), ("speedo", "related", ("speedometer",)),
    ]:
        rows_ = having(*tokens)
        if rows_:
            add("synonym", query, rows_, evidence)
    # G. one-letter typos in a distinctive word
    g = 0
    used_words: set[str] = set()
    for r in uniq:
        words = [w for w in normalize_phrase(r["desc"]).split() if len(w) >= 7 and w.isalpha() and w not in used_words]
        if not words or g >= 12:
            continue
        w = words[0]
        typo = w[:3] + w[4:]  # delete one letter
        if typo in vocab:
            continue
        rows_ = having(w)
        if len(rows_) > 6:
            continue
        used_words.add(w)
        add("typo", normalize_phrase(r["desc"]).replace(w, typo), rows_, "typo")
        g += 1
    # H. natural questions
    templates = ["do you have a {d}?", "what is the part number of the {d}?", "I need the {d}", "looking for {d}"]
    for i, r in enumerate(uniq[3::max(len(uniq) // 10, 1)][:10]):
        add("natural", templates[i % 4].format(d=normalize_phrase(r["desc"])), [r])
    # I. cross-assembly ambiguity: a common component name
    for q, toks in [("bearing", ("bearing",)), ("oil seal", ("oil", "seal")), ("spark plug", ("spark", "plug")),
                    ("piston", ("piston",)), ("clutch plate", ("clutch", "plate")), ("speedometer", ("speedometer",))]:
        rows_ = having(*toks)
        if rows_:
            add("cross_assembly", q, rows_)
    # J. parent context: a component word plus words of the assembly it belongs to
    j = 0
    for asm_no in (31, 35, 14, 6, 29, 33, 5, 11, 22, 23):
        a_rows = [r for r in R if r["asm"] == asm_no]
        if not a_rows:
            continue
        name_words = [w for w in normalize_phrase(a_rows[0]["asm_name"]).split() if w not in {"assembly", "assly", "and"}][:3]
        for r in a_rows:
            toks = [t for t in r["tokens"] if len(t) >= 5 and t.isalpha() and t not in name_words]
            for t in sorted(toks):
                holders = [x for x in a_rows if t in x["tokens"]]
                elsewhere = [x for x in R if t in x["tokens"] and x["asm"] != asm_no]
                if len(holders) == 1 and elsewhere:
                    add("parent_context", f"{t} {' '.join(name_words)}", holders)
                    j += 1
                    break
            else:
                continue
            break

    # ---- negatives (only terms that really are absent) ------------------------------------------------
    for term in ["turbocharger", "radiator", "airbag", "windshield wiper", "air conditioner", "gps tracker",
                 "fuel injector pump", "exhaust catalytic converter sensor", "cd player", "sunroof",
                 "steering wheel", "differential gear"]:
        if not any(set(term.split()) <= r["tokens"] for r in R):
            add("absent_part", term, [], qtype="negative")
    for q in ["clutch plate for the Pulsar 150", "front tyre for Apache RTR", "chain sprocket for Splendor",
              "do you have a spark plug for the Honda Shine?"]:
        add("other_model", q, [], qtype="negative")
    # a modifier the catalogue contradicts: only if no row legitimately has it
    for q, banned in [("rear axle", ("axle", "rear")), ("external circlip", ("circlip", "external")),
                      ("rear fork", ("fork", "rear")), ("front swing arm", ("swing", "front")),
                      ("rear disc caliper", ("caliper", "rear")), ("front kick starter", ("kick", "front")),
                      ("internal spark plug", ("plug", "internal"))]:
        if not having(*banned):
            add("modifier_conflict", q, [], qtype="negative")
    for q in ["what is the capital of France?", "tell me a joke", "how is the weather today?", "who won the match",
              "recommend a good restaurant"]:
        add("unrelated", q, [], qtype="negative")

    # ---- ids and fixed splits ------------------------------------------------------------------------
    counters = defaultdict(int)
    for q in queries:
        i = counters[q["category"]]
        counters[q["category"]] += 1
        q["id"] = f"{'P' if q['type'] == 'positive' else 'N'}-{q['category'][:4].upper()}-{i + 1:02d}"
        q["split"] = "dev" if i % 2 == 0 else "heldout"
    ids = [q["id"] for q in queries]
    assert len(ids) == len(set(ids)) and len({q["query"].lower() for q in queries}) == len(queries)

    doc = {
        "version": 1,
        "description": ("Full-catalogue retrieval evaluation (88-page Pulsar N-125 catalogue). 'expected' lists acceptable "
                        "results as 'PARTNUMBER@ASSEMBLY'; any listed result counts as a hit and shared parts list "
                        "every assembly they belong to. All expected values were derived from the verified database. "
                        "Splits were fixed before any retrieval tuning: tune on 'dev', report 'heldout' once."),
        "queries": queries,
    }
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    pos = sum(q["type"] == "positive" for q in queries)
    print(f"{len(queries)} queries ({pos} positive, {len(queries) - pos} negative) -> {OUT}")
    for cat, n in sorted(counters.items()):
        print(f"  {cat:22} {n}")


if __name__ == "__main__":
    main()
