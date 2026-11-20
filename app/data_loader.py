"""Load and validate the verified source dataset (read-only)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import DATA_FILE

# Expectations for THIS specific dataset (not universal catalogue rules).
EXPECTED_RECORD_COUNT = 16
EXPECTED_TOTAL_QUANTITY = 18
EXPECTED_PAGES = {49, 50}


class DatasetError(ValueError):
    """Raised when the source dataset fails validation."""


@dataclass(frozen=True)
class Dataset:
    source_document: str
    source_document_page_count: int
    model_name: str
    model_code: str
    section_number: int
    assembly_name: str
    items: list[dict[str, Any]]


def validate(data: dict[str, Any]) -> list[str]:
    """Return a list of problems (empty if valid)."""
    problems: list[str] = []
    items = data.get("items", [])

    if len(items) != EXPECTED_RECORD_COUNT:
        problems.append(f"expected {EXPECTED_RECORD_COUNT} items, found {len(items)}")
    if data.get("record_count") != len(items):
        problems.append(
            f"record_count field ({data.get('record_count')}) != items ({len(items)})"
        )
    total = sum(i["quantity"] for i in items)
    if total != EXPECTED_TOTAL_QUANTITY:
        problems.append(f"expected total quantity {EXPECTED_TOTAL_QUANTITY}, found {total}")
    if data.get("total_quantity") != total:
        problems.append(f"total_quantity field ({data.get('total_quantity')}) != computed ({total})")

    pages = {i["source_pdf_page"] for i in items}
    if pages != EXPECTED_PAGES:
        problems.append(f"expected original pages {sorted(EXPECTED_PAGES)}, found {sorted(pages)}")

    keys = [i["part_number_search"] for i in items]
    if len(set(keys)) != len(keys):
        problems.append("duplicate part_number_search values")
    serials = [i["serial_number"] for i in items]
    if len(set(serials)) != len(serials):
        problems.append("duplicate serial numbers")

    for i in items:
        if i["part_number_search"] != i["part_number"].upper():
            problems.append(f"serial {i['serial_number']}: search key is not upper(part_number)")
        # Dataset-specific check (documented in the JSON notes), not a general rule.
        if i["serial_number"] != i["diagram_callout_number"]:
            problems.append(
                f"serial {i['serial_number']}: callout {i['diagram_callout_number']} differs"
            )
    return problems


def load_dataset(path: Path = DATA_FILE) -> Dataset:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        problems = validate(data)
        if problems:
            raise DatasetError("Dataset validation failed:\n- " + "\n- ".join(problems))
        return Dataset(
            source_document=data["source_document"],
            source_document_page_count=data["source_document_page_count"],
            model_name=data["vehicle"]["model"],
            model_code=data["vehicle"]["model_code"],
            section_number=data["catalogue_section"]["section_number"],
            assembly_name=data["catalogue_section"]["name"],
            items=data["items"],
        )
    except (json.JSONDecodeError, KeyError) as exc:
        raise DatasetError(f"Malformed dataset ({type(exc).__name__}: {exc})") from exc
