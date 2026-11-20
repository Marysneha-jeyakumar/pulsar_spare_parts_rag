"""Owner-approved synonym dictionary (data/synonyms.json).

Two separate relations:
  equivalent  same meaning; supports normal retrieval (may give a confident match)
  related     similar but NOT interchangeable; retrieval caps the result at a
              labelled "Did you mean?" suggestion

Synonyms only help to FIND records. They never change what is displayed: part
numbers, descriptions, quantities and pages always come from PostgreSQL.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from app import config

SYNONYMS_FILE = config.PROJECT_ROOT / "data" / "synonyms.json"
EQUIVALENT = "equivalent"
RELATED = "related"
_WORDS = re.compile(r"[a-z0-9]+")


class SynonymFileError(ValueError):
    """The synonym file is missing or inconsistent."""


def _words(text: str) -> tuple[str, ...]:
    return tuple(_WORDS.findall(text.lower()))


@dataclass(frozen=True)
class SynonymEntry:
    id: str
    relation: str
    terms: tuple[tuple[str, ...], ...]  # each term as a tuple of words
    maps_to: tuple[str, ...]
    catalogue_targets: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class SynonymMatch:
    """A synonym phrase found in a question."""

    phrase: str
    relation: str
    entry_id: str
    maps_to: tuple[str, ...]


class SynonymTable:
    """Phrase lookup with greedy longest-match, so 'brake rotor' wins over 'rotor'."""

    def __init__(self, entries: tuple[SynonymEntry, ...] = ()) -> None:
        self.entries = entries
        self._index: dict[tuple[str, ...], SynonymEntry] = {}
        for entry in entries:
            for term in entry.terms:
                self._index[term] = entry
        self._longest = max((len(t) for t in self._index), default=0)

    def __bool__(self) -> bool:
        return bool(self._index)

    def segments(self, tokens: list[str]) -> list[tuple[str, SynonymEntry | None]]:
        """Split tokens into (text, entry) pieces; entry is None for ordinary words."""
        out: list[tuple[str, SynonymEntry | None]] = []
        i = 0
        while i < len(tokens):
            for size in range(min(self._longest, len(tokens) - i), 0, -1):
                key = tuple(tokens[i:i + size])
                entry = self._index.get(key)
                if entry:
                    out.append((" ".join(key), entry))
                    i += size
                    break
            else:
                out.append((tokens[i], None))
                i += 1
        return out


def load_synonyms(path: Path = SYNONYMS_FILE) -> SynonymTable:
    """Load and validate the dictionary. Raises SynonymFileError on any inconsistency."""
    if not path.exists():
        raise SynonymFileError(f"Synonym file not found: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SynonymFileError(f"Synonym file is not valid JSON: {exc}") from exc

    excluded: set[tuple[str, ...]] = set()
    for item in doc.get("do_not_map", []):
        for part in str(item["term"]).split("/"):
            if _words(part):
                excluded.add(_words(part))

    entries: list[SynonymEntry] = []
    seen: dict[tuple[str, ...], str] = {}
    for relation in (EQUIVALENT, RELATED):
        for raw in doc.get(relation, []):
            terms = tuple(dict.fromkeys(_words(t) for t in raw["terms"]))
            maps_to = tuple(_words(" ".join(raw["maps_to"])))
            if not terms or not maps_to or any(not t for t in terms):
                raise SynonymFileError(f"{raw.get('id')}: empty terms or maps_to")
            for term in terms:
                if term in seen:
                    raise SynonymFileError(
                        f"term {' '.join(term)!r} appears in both {seen[term]} and {raw['id']}")
                if term in excluded:
                    raise SynonymFileError(f"{raw['id']}: excluded term {' '.join(term)!r} must not be mapped")
                seen[term] = raw["id"]
            entries.append(SynonymEntry(raw["id"], relation, terms, maps_to,
                                        tuple(raw.get("catalogue_targets", [])), raw.get("note", "")))
    return SynonymTable(tuple(entries))


_default: SynonymTable | None = None


def get_default_table() -> SynonymTable:
    """The configured table: the approved file, or an empty table when disabled."""
    global _default
    if not config.SYNONYMS_ENABLED:
        return SynonymTable()
    if _default is None:
        _default = load_synonyms()
    return _default
