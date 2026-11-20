"""Central configuration. Secrets come only from environment variables / .env."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_FILE = PROJECT_ROOT / "data" / "spare_parts.json"
SCHEMA_FILE = PROJECT_ROOT / "sql" / "schema.sql"

STAGE4_EXTENSIONS_FILE = PROJECT_ROOT / "sql" / "stage4_extensions.sql"

# Owner-approved synonym dictionary (data/synonyms.json). Set SYNONYMS_ENABLED=false to disable.
SYNONYMS_ENABLED = os.getenv("SYNONYMS_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
EMBEDDING_DIMENSIONS = 384

# LLM answer generation (Stage 4). The API key is read by the Anthropic SDK
# from ANTHROPIC_API_KEY and is never stored, logged or printed by this code.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "offline").strip().lower()  # offline | anthropic
LLM_MODEL = os.getenv("LLM_MODEL", "claude-haiku-5-5").strip()
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
# Restrict retrieval to some assembly numbers, e.g. RETRIEVAL_SCOPE=28 (empty = the whole catalogue).
RETRIEVAL_SCOPE: tuple[int, ...] | None = tuple(
    int(x) for x in os.getenv("RETRIEVAL_SCOPE", "").replace(" ", "").split(",") if x.isdigit()) or None
# Web chatbot: maximum Claude API ATTEMPTS per browser session (every attempt counts).
MAX_LLM_CALLS_PER_SESSION = max(0, int(os.getenv("MAX_LLM_CALLS_PER_SESSION", "20")))
# Show technical details (retrieval tier, reasons) in the web app. Off by default.
CHAT_DEBUG = os.getenv("CHAT_DEBUG", "false").strip().lower() in ("1", "true", "yes", "on")


class ConfigError(RuntimeError):
    """Raised when required configuration is missing."""


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise ConfigError(
            "DATABASE_URL is not set. Copy .env.example to .env and fill it in."
        )
    return url
