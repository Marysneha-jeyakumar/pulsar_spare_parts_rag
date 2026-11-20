"""Apply the (idempotent, non-destructive) schema."""
from __future__ import annotations

import sys

from app.config import SCHEMA_FILE, STAGE4_EXTENSIONS_FILE
from app.db import DatabaseUnavailableError, connect

# Applied in order; all are idempotent and non-destructive.
SQL_FILES = [SCHEMA_FILE, STAGE4_EXTENSIONS_FILE]


def main() -> int:
    for path in SQL_FILES:
        if not path.exists():
            print(f"ERROR: SQL file not found: {path}", file=sys.stderr)
            return 1
    try:
        # The vector extension is created by the schema itself.
        with connect(with_vector=False) as conn:
            for path in SQL_FILES:
                conn.execute(path.read_text(encoding="utf-8"))
    except DatabaseUnavailableError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("Database schema applied. pgvector extension and tables are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
