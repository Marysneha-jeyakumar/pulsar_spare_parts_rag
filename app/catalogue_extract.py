"""Extract the parts tables from the original manufacturer catalogue PDF (text only, no OCR).

Source: data/source/Pulsar-N-125 (00JZF7ZZ).pdf. Every parts page has a header
("Pulsar N-125 (00JZF7ZZ)" and "<n>. <assembly name>") and a table with fixed columns:
Sr. No. | Part No. | Description | QTY. | Remark. Rows are located by their serial-number word
and the other columns are assigned by x position, so wrapped descriptions stay with their row.

Nothing here decides what is trusted: rows carry `flags` for anything unusual and the
validation step (app/catalogue_validate.py) decides what may be imported.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.config import PROJECT_ROOT

SOURCE_PDF = PROJECT_ROOT / "data" / "source" / "Pulsar-N-125 (00JZF7ZZ).pdf"
EXTRACT_FILE = PROJECT_ROOT / "data" / "catalogue" / "extracted.json"
EXPECTED_PAGES = 88
FIRST_PARTS_PAGE = 6  # pages 1-5 are the cover and the image-only pictorial index

# Column boundaries (PDF points), identical on every parts page.
X_SR_MIN, X_SR_MAX = 415.0, 452.0
X_PN_MAX = 509.5  # part numbers start before this, descriptions at or after it
X_QTY_MIN, X_REMARK_MIN = 735.0, 766.0
Y_HEADER_MAX = 56.0  # the page header (model and assembly title) is above this
_HEADER_WORDS = {"Sr.", "No.", "Part", "Description", "QTY.", "Remark"}
_TITLE_RE = re.compile(r"^(\d+)\.\s*(.+)$")
_MODEL_RE = re.compile(r"^(.*?)\s*\(([A-Z0-9]+)\)\s*$")


class ExtractionError(RuntimeError):
    """The PDF is missing or is not the expected catalogue."""


@dataclass
class ExtractedRow:
    model_name: str
    model_code: str
    assembly_number: int
    assembly_name: str
    serial_number: int
    part_number: str
    description: str
    quantity: int | None
    quantity_raw: str
    remark: str
    page: int  # 1-based page in the ORIGINAL 88-page PDF
    flags: list[str] = field(default_factory=list)


@dataclass
class PageInfo:
    page: int
    assembly_number: int | None
    assembly_name: str
    model_name: str
    model_code: str
    row_count: int
    has_table_header: bool
    warnings: list[str] = field(default_factory=list)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _page_header(words: list[tuple]) -> tuple[str, str, int | None, str]:
    top = [w for w in words if w[3] <= Y_HEADER_MAX + 4]
    left = " ".join(w[4] for w in sorted((w for w in top if w[0] < 300), key=lambda w: (round(w[1]), w[0])))
    right = " ".join(w[4] for w in sorted((w for w in top if w[0] >= 400), key=lambda w: (round(w[1]), w[0])))
    model_name, model_code = "", ""
    m = _MODEL_RE.match(left.strip())
    if m:
        model_name, model_code = m.group(1).strip(), m.group(2)
    t = _TITLE_RE.match(right.strip())
    return model_name, model_code, (int(t.group(1)) if t else None), (t.group(2).strip() if t else right.strip())


def parse_page(page: Any, page_no: int) -> tuple[PageInfo, list[ExtractedRow]]:
    words = page.get_text("words")
    model_name, model_code, asm_no, asm_name = _page_header(words)
    header_words = [w for w in words if w[4] in _HEADER_WORDS and w[1] < 100]
    table_top = max((w[3] for w in header_words), default=Y_HEADER_MAX + 4)
    body = [w for w in words if w[1] >= table_top - 1]
    sr_words = sorted((w for w in body if w[4].isdigit() and X_SR_MIN <= w[0] < X_SR_MAX), key=lambda w: w[1])
    info = PageInfo(page_no, asm_no, asm_name, model_name, model_code, 0, "Sr." in {w[4] for w in header_words})
    if asm_no is None:
        info.warnings.append("assembly title not found")
    # Column positions differ between pages, so the quantity/remark columns come from this page's header.
    qty_header = next((w for w in header_words if w[4] == "QTY."), None)
    if qty_header is None:
        info.warnings.append("QTY. header not found: default column positions used")
    qty_x0 = qty_header[0] - 1 if qty_header else X_QTY_MIN
    remark_x0 = qty_header[2] + 3 if qty_header else X_REMARK_MIN
    rows: list[ExtractedRow] = []
    claimed: set[int] = set()
    for i, sr in enumerate(sr_words):
        y_start = sr[1] - 4
        y_end = sr_words[i + 1][1] - 4 if i + 1 < len(sr_words) else float("inf")
        band = [(idx, w) for idx, w in enumerate(body) if y_start <= w[1] < y_end and w is not sr]
        claimed.update(idx for idx, _ in band)
        order = lambda w: (round(w[1]), w[0])  # noqa: E731
        qty_tokens = [w for _, w in band if qty_x0 <= w[0] < remark_x0]
        remark_tokens = sorted((w for _, w in band if w[0] >= remark_x0), key=order)
        text_tokens = sorted((w for _, w in band if X_SR_MAX <= w[0] < qty_x0), key=order)
        flags: list[str] = []
        # The part number is the first token after the serial number; the rest is the description.
        part_number = text_tokens[0][4] if text_tokens else ""
        desc_tokens = text_tokens[1:]
        qty_raw = " ".join(w[4] for w in qty_tokens)
        quantity = int(qty_raw) if re.fullmatch(r"\d{1,4}", qty_raw) else None
        rows.append(ExtractedRow(
            model_name=model_name, model_code=model_code, assembly_number=asm_no or 0,
            assembly_name=asm_name, serial_number=int(sr[4]), part_number=part_number,
            description=" ".join(w[4] for w in desc_tokens), quantity=quantity, quantity_raw=qty_raw,
            remark=" ".join(w[4] for w in remark_tokens), page=page_no, flags=flags))
    stray = [w[4] for idx, w in enumerate(body) if idx not in claimed and w not in sr_words and w[1] > table_top + 2]
    if stray:
        info.warnings.append("text outside any table row: " + " ".join(stray[:8]))
    info.row_count = len(rows)
    return info, rows


def extract_catalogue(pdf_path: Path = SOURCE_PDF) -> dict[str, Any]:
    """Parse every parts page. Raises ExtractionError if the PDF is missing or unexpected."""
    if not pdf_path.exists():
        raise ExtractionError(
            f"Source PDF not found: {pdf_path}\nPlace 'Pulsar-N-125 (00JZF7ZZ).pdf' in "
            f"{pdf_path.parent} and run again. No data is invented when the PDF is missing.")
    import pymupdf  # imported lazily: only needed for ingestion

    doc = pymupdf.open(pdf_path)
    if doc.page_count != EXPECTED_PAGES:
        raise ExtractionError(f"Expected {EXPECTED_PAGES} pages, found {doc.page_count}: wrong document?")
    pages: list[PageInfo] = []
    rows: list[ExtractedRow] = []
    for page_no in range(FIRST_PARTS_PAGE, doc.page_count + 1):
        info, page_rows = parse_page(doc[page_no - 1], page_no)
        pages.append(info)
        rows.extend(page_rows)
    codes = {p.model_code for p in pages if p.model_code}
    if codes != {"00JZF7ZZ"}:
        raise ExtractionError(f"Unexpected model code(s) in the PDF header: {sorted(codes)}")
    return {
        "source_pdf": pdf_path.name,
        "source_sha256": file_sha256(pdf_path),
        "page_count": doc.page_count,
        "first_parts_page": FIRST_PARTS_PAGE,
        "pages": [asdict(p) for p in pages],
        "rows": [asdict(r) for r in rows],
    }


def main() -> int:
    try:
        data = extract_catalogue()
    except ExtractionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    EXTRACT_FILE.parent.mkdir(parents=True, exist_ok=True)
    EXTRACT_FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    assemblies = {r["assembly_number"] for r in data["rows"]}
    print(f"Extracted {len(data['rows'])} rows from {len(assemblies)} assemblies "
          f"(pages {data['first_parts_page']}-{data['page_count']}) -> {EXTRACT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
