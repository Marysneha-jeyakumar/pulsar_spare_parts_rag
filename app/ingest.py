"""Idempotent ingestion: JSON -> PostgreSQL tables + pgvector embeddings."""
from __future__ import annotations

import sys

from pgvector import Vector

from app.config import EMBEDDING_MODEL
from app.data_loader import DatasetError, load_dataset
from app.db import DatabaseUnavailableError, connect
from app.embeddings import build_embedding_text, generate_embeddings


class IngestConflictError(RuntimeError):
    """An existing part conflicts with the incoming data."""


def main() -> int:
    try:
        ds = load_dataset()
        print(f"Dataset validated: {len(ds.items)} records.")

        texts = [build_embedding_text(ds, item) for item in ds.items]
        print(f"Generating embeddings locally with {EMBEDDING_MODEL} (CPU)...")
        vectors = generate_embeddings(texts)
        print(f"Generated {len(vectors)} embeddings of {len(vectors[0])} dimensions.")

        # One transaction: either everything is saved or nothing is.
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO vehicle_models
                    (model_name, model_code, source_document, source_document_page_count)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (model_code) DO UPDATE SET
                    model_name = EXCLUDED.model_name,
                    source_document = EXCLUDED.source_document,
                    source_document_page_count = EXCLUDED.source_document_page_count
                RETURNING id
                """,
                (ds.model_name, ds.model_code, ds.source_document,
                 ds.source_document_page_count),
            )
            model_id = cur.fetchone()[0]

            cur.execute(
                """
                INSERT INTO assemblies (model_id, section_number, assembly_name)
                VALUES (%s, %s, %s)
                ON CONFLICT (model_id, section_number) DO UPDATE SET
                    assembly_name = EXCLUDED.assembly_name
                RETURNING id
                """,
                (model_id, ds.section_number, ds.assembly_name),
            )
            assembly_id = cur.fetchone()[0]

            for item, text, vec in zip(ds.items, texts, vectors):
                # Parts are shared across assemblies/models. Never silently
                # overwrite an existing part whose text differs.
                cur.execute(
                    "SELECT id, part_number, description FROM spare_parts "
                    "WHERE part_number_search = %s",
                    (item["part_number_search"],),
                )
                row = cur.fetchone()
                if row is None:
                    cur.execute(
                        "INSERT INTO spare_parts (part_number, part_number_search, description) "
                        "VALUES (%s, %s, %s) RETURNING id",
                        (item["part_number"], item["part_number_search"], item["description"]),
                    )
                    part_id = cur.fetchone()[0]
                else:
                    part_id, old_number, old_desc = row
                    if old_number != item["part_number"] or old_desc != item["description"]:
                        raise IngestConflictError(
                            f"Part {item['part_number_search']} already exists with different "
                            f"data ({old_number!r}, {old_desc!r}). Not overwriting; "
                            "resolve manually."
                        )

                cur.execute(
                    """
                    INSERT INTO assembly_parts
                        (assembly_id, spare_part_id, serial_number,
                         diagram_callout_number, quantity, source_pdf_page)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (assembly_id, serial_number, spare_part_id) DO UPDATE SET
                        spare_part_id = EXCLUDED.spare_part_id,
                        diagram_callout_number = EXCLUDED.diagram_callout_number,
                        quantity = EXCLUDED.quantity,
                        source_pdf_page = EXCLUDED.source_pdf_page
                    RETURNING id
                    """,
                    (assembly_id, part_id, item["serial_number"],
                     item["diagram_callout_number"], item["quantity"],
                     item["source_pdf_page"]),
                )
                assembly_part_id = cur.fetchone()[0]

                cur.execute(
                    """
                    INSERT INTO part_embeddings
                        (assembly_part_id, embedding, embedding_text, embedding_model)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (assembly_part_id) DO UPDATE SET
                        embedding = EXCLUDED.embedding,
                        embedding_text = EXCLUDED.embedding_text,
                        embedding_model = EXCLUDED.embedding_model
                    """,
                    (assembly_part_id, Vector(vec), text, EMBEDDING_MODEL),
                )
    except (DatasetError, DatabaseUnavailableError, IngestConflictError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Ingestion complete: {ds.model_name} ({ds.model_code}), "
          f"assembly {ds.section_number} - {ds.assembly_name}, {len(ds.items)} parts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
