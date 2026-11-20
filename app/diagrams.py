"""Original-diagram extraction and lookup (no AI-generated images, no OCR).

Each catalogue page prints an exploded-view picture on its left side and the parts table on its right.
This module crops THAT region from the original PDF once, at build time, and stores it as a PNG under
data/diagrams/ together with a manifest. During chat nothing touches the PDF: the app only reads the
cached PNG files.

What is and is not verified
  * Verified: which PDF page(s) belong to an assembly, and which page a part's table row is on.
  * NOT verified: the position of a callout number inside the picture. The numbers are part of the
    raster artwork, so no coordinates are available. The app therefore shows the original picture and
    the part's Sr. No. (the number printed in the picture) and never claims a part is highlighted.

CLI:  python -m app.diagrams            (extract, skipping pages already cached)
      python -m app.diagrams --force    (re-extract everything)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from . import config

ROOT = Path(__file__).resolve().parent.parent
SOURCE_PDF = ROOT / "data" / "source" / "Pulsar-N-125 (00JZF7ZZ).pdf"
EXTRACT_FILE = ROOT / "data" / "catalogue" / "extracted.json"
DIAGRAM_DIR = ROOT / "data" / "diagrams"
MANIFEST = DIAGRAM_DIR / "manifest.json"
DPI = 200
PAD = 4.0  # points of margin around the picture area
MIN_SIDE = 80.0  # a region smaller than this (points) is not treated as a diagram


@dataclass(frozen=True)
class DiagramPage:
    assembly_number: int
    assembly_name: str
    page: int  # 1-based PDF page
    file: str  # file name inside data/diagrams/
    width: int
    height: int
    sha256: str = ""  # identical pictures (continuation pages of one assembly) share a digest

    @property
    def path(self) -> Path:
        return DIAGRAM_DIR / self.file


def _picture_rect(page):
    """Union of the picture rectangles on the left half of a page, or None if there is no picture."""
    import pymupdf

    rects = [r for info in page.get_image_info() if (r := pymupdf.Rect(info["bbox"])) and not r.is_empty]
    left = [r for r in rects if r.x1 <= page.rect.width * 0.5 + 2]
    if not left:
        return None
    union = pymupdf.Rect(left[0])
    for r in left[1:]:
        union |= r
    if union.width < MIN_SIDE or union.height < MIN_SIDE:
        return None
    union = pymupdf.Rect(union.x0 - PAD, union.y0 - PAD, union.x1 + PAD, union.y1 + PAD)
    return union & page.rect


def extract_diagrams(force: bool = False) -> dict:
    import pymupdf

    meta = json.loads(EXTRACT_FILE.read_text(encoding="utf-8"))
    sha = hashlib.sha256(SOURCE_PDF.read_bytes()).hexdigest()
    if sha != meta["source_sha256"]:
        raise RuntimeError("The PDF on disk is not the one the catalogue was extracted from.")
    DIAGRAM_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(SOURCE_PDF)
    entries, missing = [], []
    for info in meta["pages"]:
        pno = info["page"]
        name = f"asm{info['assembly_number']:02d}_p{pno:02d}.png"
        out = DIAGRAM_DIR / name
        rect = _picture_rect(doc[pno - 1])
        if rect is None:
            missing.append({"assembly_number": info["assembly_number"], "page": pno})
            continue
        if force or not out.exists():
            doc[pno - 1].get_pixmap(dpi=DPI, clip=rect).save(out)
        pix = pymupdf.Pixmap(str(out))
        entries.append({"assembly_number": info["assembly_number"], "assembly_name": info["assembly_name"],
                        "page": pno, "file": name, "width": pix.width, "height": pix.height,
                        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                        "clip_points": [round(v, 1) for v in (rect.x0, rect.y0, rect.x1, rect.y1)]})
    manifest = {
        "source_pdf": SOURCE_PDF.name, "source_sha256": sha, "dpi": DPI,
        "callouts": "Callout numbers are part of the original raster picture; no verified coordinates exist. "
                    "Only the Sr. No. from the parts table is shown, never a highlight.",
        "diagrams": entries, "pages_without_diagram": missing,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------- lookup (used by the app)
_cache: dict | None = None


def _load() -> dict:
    global _cache
    if _cache is None:
        if MANIFEST.exists():
            _cache = json.loads(MANIFEST.read_text(encoding="utf-8"))
        else:
            _cache = {"diagrams": [], "pages_without_diagram": []}
    return _cache


def reset_cache() -> None:
    global _cache
    _cache = None


def _to_page(entry: dict) -> DiagramPage:
    return DiagramPage(entry["assembly_number"], entry["assembly_name"], entry["page"], entry["file"],
                       entry["width"], entry["height"], entry.get("sha256", ""))


def diagrams_for_assembly(assembly_number: int) -> list[DiagramPage]:
    pages = [_to_page(e) for e in _load()["diagrams"] if e["assembly_number"] == assembly_number]
    return [p for p in pages if p.path.exists()]


def diagram_for_page(page: int) -> DiagramPage | None:
    for e in _load()["diagrams"]:
        if e["page"] == page and (DIAGRAM_DIR / e["file"]).exists():
            return _to_page(e)
    return None


def page_of(conn, part_number: str, assembly_number: int) -> int | None:
    """PDF page of the part's table row (stored by the catalogue ingest in extracted.json)."""
    return _row_pages().get((part_number.upper(), int(assembly_number)))


_row_page_cache: dict | None = None


def _row_pages() -> dict:
    global _row_page_cache
    if _row_page_cache is None:
        if EXTRACT_FILE.exists():
            rows = json.loads(EXTRACT_FILE.read_text(encoding="utf-8"))["rows"]
            _row_page_cache = {(r["part_number"].upper(), int(r["assembly_number"])): r["page"] for r in rows}
        else:
            _row_page_cache = {}
    return _row_page_cache


def pages_with_picture(sha256: str, assembly_number: int) -> tuple[int, ...]:
    """Every PDF page of the assembly that prints this exact picture (continuation pages repeat it)."""
    return tuple(sorted(e["page"] for e in _load()["diagrams"]
                        if e.get("sha256") == sha256 and e["assembly_number"] == assembly_number))


def diagram_for_record(rec) -> DiagramPage | None:
    """Diagram for a database record: the cached picture of the PDF page the record was read from.
    Only a diagram of the same assembly is returned (never a neighbouring assembly's picture)."""
    found = diagram_for_page(int(rec.source_pdf_page))
    return found if found and found.assembly_number == int(rec.assembly_number) else None


def diagram_for_part(part_number: str, assembly_number: int) -> DiagramPage | None:
    """The diagram on the page that carries the part's table row; falls back to the assembly's first
    diagram only when the row's page is unknown. Returns None when the catalogue has no picture."""
    page = _row_pages().get((part_number.upper(), int(assembly_number)))
    if page is not None:
        return diagram_for_page(page)
    pages = diagrams_for_assembly(int(assembly_number))
    return pages[0] if pages else None


def has_diagram(part_number: str, assembly_number: int) -> bool:
    return diagram_for_part(part_number, assembly_number) is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest = extract_diagrams(force=args.force)
    print(f"diagrams cached: {len(manifest['diagrams'])}; pages without a diagram: "
          f"{len(manifest['pages_without_diagram'])}")
    for miss in manifest["pages_without_diagram"]:
        print(f"  no picture: assembly {miss['assembly_number']} page {miss['page']}")


if __name__ == "__main__":
    main()
