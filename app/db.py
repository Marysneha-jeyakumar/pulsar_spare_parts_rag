"""Database connection helpers."""
from __future__ import annotations

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_database_url


class DatabaseUnavailableError(RuntimeError):
    """Raised when PostgreSQL cannot be reached."""


def connect(*, with_vector: bool = True) -> psycopg.Connection:
    """Open a connection. Use with_vector=False before the extension exists."""
    try:
        conn = psycopg.connect(get_database_url())
    except psycopg.OperationalError as exc:
        raise DatabaseUnavailableError(
            "Cannot connect to PostgreSQL. Is the container running "
            "(docker compose ps) and are the .env credentials correct?\n"
            f"Driver message: {str(exc).strip()}"
        ) from exc
    if with_vector:
        register_vector(conn)
    return conn
