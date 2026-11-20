"""Conservative fuzzy matching helpers. Pure functions (no database or model).

Design rule: a wrong correction is worse than no correction, so every helper
refuses when the result is not clearly the single closest candidate.
"""
from __future__ import annotations

from collections.abc import Iterable


def osa_distance(a: str, b: str) -> int:
    """Edit distance counting insert, delete, substitute and adjacent swap as 1."""
    if a == b:
        return 0
    rows = len(a) + 1
    cols = len(b) + 1
    d = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        d[i][0] = i
    for j in range(cols):
        d[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def max_word_edits(length: int) -> int:
    """Allowed edits for a word: none below 4 letters, one up to 8, two beyond."""
    if length < 4:
        return 0
    return 1 if length <= 8 else 2


def closest_word(word: str, candidates: Iterable[str], protected: frozenset[str] = frozenset()) -> str | None:
    """Return the single candidate within the allowed edit distance, else None.

    Refuses when: the word is already known or protected, it is too short, it
    contains digits, the first letter differs, or two candidates tie.
    """
    allowed = max_word_edits(len(word))
    if allowed == 0 or not word.isalpha() or word in protected:
        return None
    best: list[str] = []
    best_distance = allowed + 1
    for candidate in candidates:
        if candidate == word:
            return None  # already a known word
        if abs(len(candidate) - len(word)) > allowed or candidate[0] != word[0]:
            continue
        distance = osa_distance(word, candidate)
        if distance > allowed:
            continue
        if distance < best_distance:
            best, best_distance = [candidate], distance
        elif distance == best_distance and candidate not in best:
            best.append(candidate)
    return best[0] if len(best) == 1 else None


def near_part_numbers(token: str, part_numbers: Iterable[str], max_distance: int = 1) -> list[str]:
    """Stored part numbers one edit away from a part-number-like token.

    Used only to *suggest* ("Did you mean ...?"); never to confirm a match.
    Returns [] when the token is itself a stored part number or the closest
    candidate is not unique.
    """
    token = token.upper()
    known = list(part_numbers)
    if token in known or len(token) < 5:
        return []
    close = [pn for pn in known if abs(len(pn) - len(token)) <= max_distance
             and osa_distance(token, pn.upper()) <= max_distance]
    return close if len(close) == 1 else []
