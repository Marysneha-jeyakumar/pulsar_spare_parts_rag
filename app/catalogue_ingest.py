"""Import the validated full catalogue into PostgreSQL (idempotent, backup first, verified rows untouched).

    python -m app.catalogue_ingest            # dry run: shows what would change, changes nothing
    python -m app.catalogue_ingest --apply    # backup -> verify backup -> migration -> import -> embeddings -> checks

Safety rules
  * Only rows classed "accepted" by app.catalogue_validate are imported; quarantined rows are not.
  * The 16 verified records are never updated (inserts use DO NOTHING) and are fingerprinted before and
    after the run; any difference aborts the transaction.
  * Embeddings are generated only for assembly-part rows that have none (the original 16 keep theirs).
  * Nothing is deleted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from pgvector import Vector

from app.catalogue_extract import ExtractionError
from app.catalogue_validate import norm_desc, pn_key, run as run_validation
from app.config import EMBEDDING_MODEL, PROJECT_ROOT
from app.data_loader import Dataset
from app.db import DatabaseUnavailableError, connect
from app.embeddings import build_embedding_text, generate_embeddings

BACKUP_DIR = PROJECT_ROOT / "backups"
MIGRATION = PROJECT_ROOT / "sql" / "migrations" / "001_allow_variant_rows.sql"
CONTAINER = "pulsar-parts-db"
TABLES = ("vehicle_models", "assemblies", "spare_parts", "assembly_parts", "part_embeddings")
VERIFIED_ASSEMBLY = 28


class IngestError(RuntimeError):
    """Ingestion stopped before or while changing data."""


# --------------------------------------------------------------------------- #
# Backup (verified)
# --------------------------------------------------------------------------- #
def _docker(args: list[str], **kw: Any) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["docker", "exec", *args], **kw)
    except FileNotFoundError as exc:
        raise IngestError("The docker command was not found; cannot take a backup.") from exc


def table_counts(conn: Any) -> dict[str, int]:
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}  # fixed table names


def make_backup(conn: Any, label: str = "pre_catalogue") -> Path:
    """pg_dump (custom format) from inside the container, then verify it. Returns the dump path."""
    BACKUP_DIR.mkdir(exist_ok=True)
    path = BACKUP_DIR / f"pulsar_parts_{datetime.now():%Y%m%d_%H%M%S}_{label}.dump"
    counts = table_counts(conn)
    with path.open("wb") as handle:
        done = _docker([CONTAINER, "sh", "-c", 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc'],
                       stdout=handle, stderr=subprocess.PIPE)
    if done.returncode != 0:
        path.unlink(missing_ok=True)
        raise IngestError("pg_dump failed: " + done.stderr.decode(errors="replace")[:300])
    verify_backup(path, counts)
    return path


def verify_backup(path: Path, counts: dict[str, int]) -> None:
    """The dump must be non-empty, a PostgreSQL custom archive, and list data for every table."""
    size = path.stat().st_size
    if size < 1000 or path.read_bytes()[:5] != b"PGDMP":
        raise IngestError(f"Backup {path.name} is not a valid PostgreSQL archive ({size} bytes).")
    with path.open("rb") as handle:
        listing = _docker(["-i", CONTAINER, "pg_restore", "-l"], stdin=handle, capture_output=True)
    if listing.returncode != 0:
        raise IngestError("pg_restore could not read the backup: " + listing.stderr.decode(errors="replace")[:300])
    toc = listing.stdout.decode(errors="replace")
    missing = [t for t in TABLES if f"TABLE DATA public {t} " not in toc]
    if missing:
        raise IngestError(f"Backup does not contain data for: {missing}")
    sidecar = {"file": path.name, "bytes": size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "row_counts_at_backup": counts, "verified_with": "pg_restore -l"}
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Fingerprint of the verified records
# --------------------------------------------------------------------------- #
def verified_fingerprint(conn: Any) -> str:
    rows = conn.execute(
        """
        SELECT sp.part_number, sp.part_number_search, sp.description, ap.serial_number,
               ap.diagram_callout_number, ap.quantity, ap.source_pdf_page, a.assembly_name, vm.model_code,
               md5(pe.embedding::text), pe.embedding_text, pe.embedding_model
        FROM assembly_parts ap
        JOIN spare_parts sp ON sp.id = ap.spare_part_id
        JOIN assemblies a ON a.id = ap.assembly_id
        JOIN vehicle_models vm ON vm.id = a.model_id
        LEFT JOIN part_embeddings pe ON pe.assembly_part_id = ap.id
        WHERE a.section_number = %s
        ORDER BY ap.serial_number
        """, (VERIFIED_ASSEMBLY,)).fetchall()
    return hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Migration and import
# --------------------------------------------------------------------------- #
def migration_needed(conn: Any) -> bool:
    old = conn.execute(
        "SELECT 1 FROM pg_constraint WHERE conrelid = 'assembly_parts'::regclass "
        "AND conname = 'assembly_parts_assembly_id_serial_number_key'").fetchone()
    return old is not None


def apply_migration(conn: Any) -> None:
    conn.execute(MIGRATION.read_text(encoding="utf-8"))


def plan(conn: Any, accepted: list[dict[str, Any]]) -> dict[str, int]:
    """How many rows an import would add (nothing is changed)."""
    have_parts = {r[0] for r in conn.execute("SELECT part_number_search FROM spare_parts").fetchall()}
    have_asm = {r[0] for r in conn.execute("SELECT section_number FROM assemblies").fetchall()}
    have_links = {(r[0], r[1], r[2]) for r in conn.execute(
        "SELECT a.section_number, ap.serial_number, sp.part_number_search FROM assembly_parts ap "
        "JOIN assemblies a ON a.id = ap.assembly_id JOIN spare_parts sp ON sp.id = ap.spare_part_id").fetchall()}
    new_parts = {r["part_number"].upper() for r in accepted} - have_parts
    new_asm = {r["assembly_number"] for r in accepted} - have_asm
    new_links = [r for r in accepted if (r["assembly_number"], r["serial_number"], r["part_number"].upper()) not in have_links]
    return {"new_assemblies": len(new_asm), "new_spare_parts": len(new_parts), "new_assembly_parts": len(new_links)}


def import_rows(conn: Any, accepted: list[dict[str, Any]]) -> dict[str, int]:
    model = conn.execute("SELECT id, model_name FROM vehicle_models WHERE model_code = '00JZF7ZZ'").fetchone()
    if model is None:
        raise IngestError("Model 00JZF7ZZ is not in the database; run the Stage 3 ingestion first.")
    model_id = model[0]
    added = {"assemblies": 0, "spare_parts": 0, "assembly_parts": 0}

    asm_ids: dict[int, int] = {}
    for no, name in sorted({(r["assembly_number"], r["assembly_name"]) for r in accepted}):
        row = conn.execute("SELECT id, assembly_name FROM assemblies WHERE model_id = %s AND section_number = %s",
                           (model_id, no)).fetchone()
        if row is None:
            row = conn.execute("INSERT INTO assemblies (model_id, section_number, assembly_name) "
                               "VALUES (%s, %s, %s) RETURNING id, assembly_name", (model_id, no, name)).fetchone()
            added["assemblies"] += 1
        elif row[1] != name:
            raise IngestError(f"Assembly {no} exists as {row[1]!r} but the catalogue says {name!r}")
        asm_ids[no] = row[0]

    part_ids: dict[str, int] = {}
    for r in accepted:
        key = r["part_number"].upper()
        if key in part_ids:
            continue
        row = conn.execute("SELECT id, part_number, description FROM spare_parts WHERE part_number_search = %s",
                           (key,)).fetchone()
        if row is None:
            row = conn.execute("INSERT INTO spare_parts (part_number, part_number_search, description) "
                               "VALUES (%s, %s, %s) RETURNING id, part_number, description",
                               (r["part_number"], key, r["description"])).fetchone()
            added["spare_parts"] += 1
        elif row[1] != r["part_number"] or norm_desc(row[2]) != norm_desc(r["description"]):
            raise IngestError(f"{key} already exists with different data: {row[1]!r} / {row[2]!r}")
        part_ids[key] = row[0]

    for r in accepted:
        cur = conn.execute(
            "INSERT INTO assembly_parts (assembly_id, spare_part_id, serial_number, diagram_callout_number, "
            "quantity, source_pdf_page) VALUES (%s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (assembly_id, serial_number, spare_part_id) DO NOTHING",
            (asm_ids[r["assembly_number"]], part_ids[r["part_number"].upper()], r["serial_number"],
             r["serial_number"], r["quantity"], r["page"]))
        added["assembly_parts"] += cur.rowcount
    return added


def add_embeddings(conn: Any) -> int:
    """Embeddings ONLY for assembly-part rows that have none (model: the existing E5 model)."""
    rows = conn.execute(
        """
        SELECT ap.id, vm.model_name, vm.model_code, a.section_number, a.assembly_name, sp.part_number, sp.description
        FROM assembly_parts ap
        JOIN spare_parts sp ON sp.id = ap.spare_part_id
        JOIN assemblies a ON a.id = ap.assembly_id
        JOIN vehicle_models vm ON vm.id = a.model_id
        LEFT JOIN part_embeddings pe ON pe.assembly_part_id = ap.id
        WHERE pe.assembly_part_id IS NULL ORDER BY ap.id
        """).fetchall()
    if not rows:
        return 0
    texts = []
    for apid, mname, mcode, asm_no, asm_name, pn, desc in rows:
        ds = Dataset("catalogue", 88, mname, mcode, asm_no, asm_name, [])
        texts.append(build_embedding_text(ds, {"part_number": pn, "description": desc}))
    for start in range(0, len(rows), 64):
        chunk = slice(start, start + 64)
        vectors = generate_embeddings(texts[chunk])
        for (apid, *_), text, vec in zip(rows[chunk], texts[chunk], vectors):
            conn.execute("INSERT INTO part_embeddings (assembly_part_id, embedding, embedding_text, embedding_model) "
                         "VALUES (%s, %s, %s, %s)", (apid, Vector(vec), text, EMBEDDING_MODEL))
    return len(rows)


def integrity_report(conn: Any) -> dict[str, Any]:
    q = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    return {
        "counts": table_counts(conn),
        "assembly_parts_without_embedding": q(
            "SELECT COUNT(*) FROM assembly_parts ap LEFT JOIN part_embeddings pe ON pe.assembly_part_id = ap.id "
            "WHERE pe.assembly_part_id IS NULL"),
        "embeddings_wrong_dimension": q("SELECT COUNT(*) FROM part_embeddings WHERE vector_dims(embedding) <> 384"),
        "duplicate_part_keys": q("SELECT COUNT(*) FROM (SELECT part_number_search FROM spare_parts "
                                 "GROUP BY 1 HAVING COUNT(*) > 1) d"),
        "duplicate_links": q("SELECT COUNT(*) FROM (SELECT assembly_id, serial_number, spare_part_id "
                             "FROM assembly_parts GROUP BY 1,2,3 HAVING COUNT(*) > 1) d"),
        "orphan_spare_parts": q("SELECT COUNT(*) FROM spare_parts sp WHERE NOT EXISTS "
                                "(SELECT 1 FROM assembly_parts ap WHERE ap.spare_part_id = sp.id)"),
        "total_quantity": q("SELECT COALESCE(SUM(quantity), 0) FROM assembly_parts"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="really change the database (default: dry run)")
    args = parser.parse_args()
    try:
        validation = run_validation()
        if not validation.ok_to_ingest:
            print("Validation found conflicts with the verified records; nothing will be imported:", file=sys.stderr)
            for c in validation.verified_conflicts:
                print("  -", c, file=sys.stderr)
            return 1
        accepted = validation.accepted
        with connect() as conn:
            before = verified_fingerprint(conn)
            counts = table_counts(conn)
            print("Current rows:", counts)
            print("Validation:", validation.summary())
            print("Plan:", plan(conn, accepted), "| migration needed:", migration_needed(conn))
            if not args.apply:
                print("Dry run only. Re-run with --apply to back up and import.")
                return 0
            backup = make_backup(conn)
            print(f"Backup verified: {backup.name} ({backup.stat().st_size} bytes)")
            conn.rollback()  # end the read transaction before the migration
            if migration_needed(conn):
                apply_migration(conn)
                print("Migration 001 applied (constraint loosened, no rows changed).")
            conn.commit()
            added = import_rows(conn, accepted)
            embedded = add_embeddings(conn)
            if verified_fingerprint(conn) != before:
                conn.rollback()
                raise IngestError("The 16 verified records changed during import: rolled back.")
            conn.commit()
            print("Imported:", added, "| embeddings added:", embedded)
            print("Integrity:", json.dumps(integrity_report(conn)))
    except (ExtractionError, IngestError, DatabaseUnavailableError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
