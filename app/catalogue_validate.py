"""Validate extracted catalogue rows before anything touches the database.

Outcome per row:
  verified     assembly 28 rows that match data/spare_parts.json exactly (already in the database)
  accepted     passed every check: safe to import
  quarantined  anything uncertain: NOT imported, written to data/catalogue/quarantine.json for review
Rows are never silently corrected.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.catalogue_extract import EXTRACT_FILE, ExtractionError
from app.config import DATA_FILE, PROJECT_ROOT

CATALOGUE_DIR = PROJECT_ROOT / "data" / "catalogue"
REPORT_FILE = CATALOGUE_DIR / "validation_report.json"
QUARANTINE_FILE = CATALOGUE_DIR / "quarantine.json"
MAX_PLAUSIBLE_QTY = 50
_PN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-/\.]{3,15}")


def pn_key(part_number: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", part_number).upper()


def norm_desc(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().upper()


def row_id(r: dict[str, Any]) -> str:
    return f"a{r['assembly_number']}-p{r['page']}-s{r['serial_number']}-{pn_key(r['part_number'])}"


@dataclass
class ValidationResult:
    verified: list[dict[str, Any]] = field(default_factory=list)
    accepted: list[dict[str, Any]] = field(default_factory=list)
    quarantined: list[dict[str, Any]] = field(default_factory=list)  # rows with a "reasons" list
    verified_conflicts: list[str] = field(default_factory=list)  # blocks ingestion
    warnings: list[str] = field(default_factory=list)

    @property
    def ok_to_ingest(self) -> bool:
        return not self.verified_conflicts

    def summary(self) -> dict[str, Any]:
        reasons = Counter(x for q in self.quarantined for x in q["reasons"])
        return {
            "rows_extracted": len(self.verified) + len(self.accepted) + len(self.quarantined),
            "verified_existing": len(self.verified),
            "accepted_for_import": len(self.accepted),
            "quarantined": len(self.quarantined),
            "quarantine_reasons": dict(reasons),
            "verified_conflicts": len(self.verified_conflicts),
            "warnings": len(self.warnings),
        }


def validate(extraction: dict[str, Any], verified_items: list[dict[str, Any]]) -> ValidationResult:
    result = ValidationResult()
    rows = extraction["rows"]
    verified_by_serial = {v["serial_number"]: v for v in verified_items}
    verified_keys = {pn_key(v["part_number"]): v for v in verified_items}

    # --- whole-catalogue checks ---------------------------------------------------------------
    assemblies: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        assemblies[r["assembly_number"]].append(r)
    numbers = sorted(assemblies)
    if numbers != list(range(1, max(numbers) + 1)):
        result.warnings.append(f"assembly numbers are not contiguous: {numbers}")
    for no, rs in assemblies.items():
        names = {r["assembly_name"] for r in rs}
        pages = sorted({r["page"] for r in rs})
        if len(names) != 1:
            result.warnings.append(f"assembly {no} has several names: {sorted(names)}")
        if pages != list(range(pages[0], pages[-1] + 1)):
            result.warnings.append(f"assembly {no} pages are not contiguous: {pages}")
        serials = Counter(r["serial_number"] for r in rs)
        repeated = sorted(s for s, c in serials.items() if c > 1)
        if repeated:
            result.warnings.append(f"assembly {no}: serial numbers shared by variant rows: {repeated[:12]}"
                                   f"{'...' if len(repeated) > 12 else ''}")
        gaps = sorted(set(range(1, max(serials) + 1)) - set(serials))
        if gaps:
            result.warnings.append(f"assembly {no}: serial numbers missing from the table: {gaps}")

    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_key[pn_key(r["part_number"])].append(r)
    conflicting = {k for k, rs in by_key.items() if len({norm_desc(r["description"]) for r in rs}) > 1}
    spelled = {k for k, rs in by_key.items() if len({r["part_number"] for r in rs}) > 1}

    # --- per row -----------------------------------------------------------------------------------
    for r in rows:
        reasons: list[str] = []
        key = pn_key(r["part_number"])
        if not _PN_RE.fullmatch(r["part_number"]):
            reasons.append("part_number_format")
        if not r["description"].strip():
            reasons.append("missing_description")
        if r["quantity"] is None or r["quantity"] <= 0:
            reasons.append("missing_or_invalid_quantity")
        elif r["quantity"] > MAX_PLAUSIBLE_QTY:
            reasons.append("implausible_quantity")
        if r["serial_number"] <= 0:
            reasons.append("invalid_serial_number")
        if r["model_code"] != "00JZF7ZZ" or not r["assembly_number"]:
            reasons.append("header_not_recognised")
        if key in conflicting:
            reasons.append("same_part_number_different_description")
        if key in spelled:
            reasons.append("same_part_number_spelled_differently")
        r = {**r, "row_id": row_id(r)}

        if r["assembly_number"] == 28:
            v = verified_by_serial.get(r["serial_number"])
            exact = (v is not None and v["part_number"] == r["part_number"] and v["description"] == r["description"]
                     and v["quantity"] == r["quantity"] and v["source_pdf_page"] == r["page"])
            if exact:
                result.verified.append(r)
            else:
                result.verified_conflicts.append(
                    f"assembly 28 serial {r['serial_number']} differs from the verified record "
                    f"({r['part_number']!r} / {r['description']!r} / qty {r['quantity']} / page {r['page']})")
            continue
        if key in verified_keys:  # a verified part number also appears elsewhere
            v = verified_keys[key]
            if v["part_number"] != r["part_number"] or norm_desc(v["description"]) != norm_desc(r["description"]):
                result.verified_conflicts.append(
                    f"{r['row_id']}: shares part number {v['part_number']} with a verified record "
                    f"but has a different spelling or description ({r['description']!r})")
                continue
        if reasons:
            result.quarantined.append({**r, "reasons": reasons})
        else:
            result.accepted.append(r)

    missing = {v["serial_number"] for v in verified_items} - {r["serial_number"] for r in result.verified}
    if missing:
        result.verified_conflicts.append(f"verified records not found in the PDF: serials {sorted(missing)}")
    return result


def run(extract_file: Path = EXTRACT_FILE, verified_file: Path = DATA_FILE) -> ValidationResult:
    if not extract_file.exists():
        raise ExtractionError(f"{extract_file} not found: run python -m app.catalogue_extract first")
    extraction = json.loads(extract_file.read_text(encoding="utf-8"))
    verified = json.loads(verified_file.read_text(encoding="utf-8"))["items"]
    return validate(extraction, verified)


def main() -> int:
    try:
        result = run()
    except ExtractionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    CATALOGUE_DIR.mkdir(parents=True, exist_ok=True)
    summary = result.summary()
    REPORT_FILE.write_text(json.dumps({"summary": summary, "warnings": result.warnings,
                                       "verified_conflicts": result.verified_conflicts}, indent=1), encoding="utf-8")
    QUARANTINE_FILE.write_text(json.dumps(result.quarantined, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    for w in result.warnings:
        print("warning:", w)
    for c in result.verified_conflicts:
        print("CONFLICT:", c)
    print(f"Report: {REPORT_FILE}\nQuarantine: {QUARANTINE_FILE}")
    return 0 if result.ok_to_ingest else 1


if __name__ == "__main__":
    raise SystemExit(main())
