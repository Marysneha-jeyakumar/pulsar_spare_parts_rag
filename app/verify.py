"""Verify database contents.

Part 1 (Stage 3): the 16 verified records of assembly 28 are exactly as in data/spare_parts.json.
Part 2 (full catalogue): the imported 88-page catalogue is complete, consistent and fully embedded.
"""
from __future__ import annotations

import json
import sys

from app.catalogue_extract import EXTRACT_FILE
from app.catalogue_validate import run as run_validation
from app.config import EMBEDDING_DIMENSIONS
from app.data_loader import (
    EXPECTED_PAGES,
    EXPECTED_RECORD_COUNT,
    EXPECTED_TOTAL_QUANTITY,
    DatasetError,
    load_dataset,
)
from app.db import DatabaseUnavailableError, connect

VERIFIED_ASSEMBLY = 28


def run_checks() -> list[tuple[str, bool, str]]:
    """Return (check name, passed, detail) tuples."""
    ds = load_dataset()
    results: list[tuple[str, bool, str]] = []

    def check(name: str, passed: bool, detail: str) -> None:
        results.append((name, passed, detail))

    with connect() as conn, conn.cursor() as cur:
        def scalar(sql: str, params: tuple = ()) -> int:
            cur.execute(sql, params)
            return int(cur.fetchone()[0])

        # ---- Part 1: the verified records (assembly 28) ------------------------------------------
        check("one motorcycle model", scalar("SELECT COUNT(*) FROM vehicle_models") == 1, "expected 1")
        cur.execute("SELECT model_name, model_code FROM vehicle_models")
        check("model matches source", cur.fetchall() == [(ds.model_name, ds.model_code)],
              f"expected {ds.model_name} / {ds.model_code}")
        cur.execute("SELECT assembly_name FROM assemblies WHERE section_number = %s", (VERIFIED_ASSEMBLY,))
        check("assembly 28 matches source", cur.fetchall() == [(ds.assembly_name,)], f"expected {ds.assembly_name}")
        n = scalar("SELECT COUNT(*) FROM assembly_parts ap JOIN assemblies a ON a.id = ap.assembly_id "
                   "WHERE a.section_number = %s", (VERIFIED_ASSEMBLY,))
        check(f"assembly 28 has {EXPECTED_RECORD_COUNT} verified records", n == EXPECTED_RECORD_COUNT, f"found {n}")
        total = scalar("SELECT COALESCE(SUM(ap.quantity), 0) FROM assembly_parts ap JOIN assemblies a "
                       "ON a.id = ap.assembly_id WHERE a.section_number = %s", (VERIFIED_ASSEMBLY,))
        check(f"assembly 28 total quantity = {EXPECTED_TOTAL_QUANTITY}", total == EXPECTED_TOTAL_QUANTITY,
              f"found {total}")
        cur.execute("SELECT DISTINCT ap.source_pdf_page FROM assembly_parts ap JOIN assemblies a "
                    "ON a.id = ap.assembly_id WHERE a.section_number = %s", (VERIFIED_ASSEMBLY,))
        pages = {r[0] for r in cur.fetchall()}
        check(f"assembly 28 original pages = {sorted(EXPECTED_PAGES)}", pages == EXPECTED_PAGES, f"found {sorted(pages)}")
        cur.execute(
            """
            SELECT ap.serial_number, sp.part_number, sp.part_number_search, sp.description, ap.quantity,
                   ap.diagram_callout_number, ap.source_pdf_page
            FROM assembly_parts ap JOIN spare_parts sp ON sp.id = ap.spare_part_id
            JOIN assemblies a ON a.id = ap.assembly_id WHERE a.section_number = %s ORDER BY ap.serial_number
            """, (VERIFIED_ASSEMBLY,))
        db_rows = cur.fetchall()
        expected_rows = [(i["serial_number"], i["part_number"], i["part_number_search"], i["description"],
                          i["quantity"], i["diagram_callout_number"], i["source_pdf_page"])
                         for i in sorted(ds.items, key=lambda i: i["serial_number"])]
        mismatches = [f"serial {e[0]}: expected {e}, got {d}" for e, d in zip(expected_rows, db_rows) if e != d]
        if len(db_rows) != len(expected_rows):
            mismatches.append(f"row count {len(db_rows)} != {len(expected_rows)}")
        check("verified part numbers, descriptions, quantities, callouts, pages match JSON", not mismatches,
              "; ".join(mismatches[:3]) or "all rows identical")
        cur.execute("SELECT part_number FROM spare_parts WHERE part_number_search = 'DH201079'")
        check("original case preserved for Dh201079", cur.fetchall() == [("Dh201079",)], "expected 'Dh201079'")
        n = scalar("SELECT COUNT(*) FROM part_embeddings pe JOIN assembly_parts ap ON ap.id = pe.assembly_part_id "
                   "JOIN assemblies a ON a.id = ap.assembly_id WHERE a.section_number = %s", (VERIFIED_ASSEMBLY,))
        check("assembly 28 keeps its 16 embeddings", n == EXPECTED_RECORD_COUNT, f"found {n}")

        # ---- Part 2: the full catalogue ----------------------------------------------------------------
        links = scalar("SELECT COUNT(*) FROM assembly_parts")
        check("every assembly-part has exactly one embedding",
              scalar("SELECT COUNT(*) FROM part_embeddings") == links and scalar(
                  "SELECT COUNT(*) FROM assembly_parts ap LEFT JOIN part_embeddings pe ON pe.assembly_part_id = ap.id "
                  "WHERE pe.assembly_part_id IS NULL") == 0, f"{links} assembly-parts")
        bad = scalar("SELECT COUNT(*) FROM part_embeddings WHERE vector_dims(embedding) <> %s", (EMBEDDING_DIMENSIONS,))
        check(f"all embeddings have {EMBEDDING_DIMENSIONS} dimensions", bad == 0, f"{bad} wrong")
        check("no duplicate part numbers",
              scalar("SELECT COUNT(*) FROM (SELECT part_number_search FROM spare_parts GROUP BY 1 HAVING COUNT(*) > 1) d") == 0,
              "duplicate part_number_search")
        check("no duplicate assembly-part links",
              scalar("SELECT COUNT(*) FROM (SELECT assembly_id, serial_number, spare_part_id FROM assembly_parts "
                     "GROUP BY 1,2,3 HAVING COUNT(*) > 1) d") == 0, "duplicate links")
        check("no orphan spare parts",
              scalar("SELECT COUNT(*) FROM spare_parts sp WHERE NOT EXISTS "
                     "(SELECT 1 FROM assembly_parts ap WHERE ap.spare_part_id = sp.id)") == 0, "orphans")
        if EXTRACT_FILE.exists():
            validation = run_validation()
            expected_links = len(validation.verified) + len(validation.accepted)
            expected_parts = len({r["part_number"].upper() for r in validation.verified + validation.accepted})
            expected_asm = len({r["assembly_number"] for r in validation.verified + validation.accepted})
            check("database matches the validated catalogue (assemblies, parts, links)",
                  (scalar("SELECT COUNT(*) FROM assemblies"), scalar("SELECT COUNT(*) FROM spare_parts"), links)
                  == (expected_asm, expected_parts, expected_links),
                  f"expected {expected_asm}/{expected_parts}/{expected_links}")
            check("quarantined rows are not in the database", all(
                scalar("SELECT COUNT(*) FROM spare_parts WHERE part_number_search = %s", (q["part_number"].upper(),)) == 0
                for q in validation.quarantined), f"{len(validation.quarantined)} quarantined rows")
    return results


def main() -> int:
    try:
        results = run_checks()
    except (DatasetError, DatabaseUnavailableError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"VERIFICATION COULD NOT RUN: {exc}", file=sys.stderr)
        return 2

    print("\nSTAGE 3 + FULL CATALOGUE VERIFICATION REPORT")
    print("=" * 60)
    failed = 0
    for name, passed, detail in results:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
        if not passed:
            failed += 1
            print(f"       problem: {detail}")
    print("=" * 60)
    if failed:
        print(f"RESULT: FAILED ({failed} of {len(results)} checks failed)")
        return 1
    print(f"RESULT: ALL {len(results)} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
