"""Validate generated answers against the retrieved database records.

The LLM may only rephrase facts that were retrieved. This module rejects an
answer that introduces unknown part numbers or numbers, omits a retrieved
record, changes a part number's original spelling, or asserts compatibility.
"""
from __future__ import annotations

import re

from app.query_processor import COMPATIBILITY, PAGE, QUANTITY
from app.retrieval import RetrievedPart

# 6-12 alphanumeric characters containing a digit: how catalogue part numbers look.
_PN_LIKE = re.compile(r"\b(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{6,12}\b")
# Standalone numbers only: digits inside an alphanumeric token (DJ151041) don't count.
_NUMBER = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?(?![A-Za-z0-9])")
_ALNUM = re.compile(r"[A-Za-z0-9]+")
_AFFIRMATIVE_COMPAT = re.compile(
    r"\b(is|are|will be|should be|it's|that's)\s+compatible\b|\bwill fit\b|"
    r"\bfits (the|your|a|an|on|in)\b|\binterchangeable\b|\bworks? with\b",
    re.IGNORECASE,
)


def _record_text(records: list[RetrievedPart]) -> str:
    return " ".join(
        f"{r.model_name} {r.model_code} {r.assembly_name} {r.part_number} {r.description}"
        for r in records
    )


def validate_answer(
    answer: str,
    records: list[RetrievedPart],
    intents: frozenset[str] = frozenset(),
    system_text: str = "",
) -> list[str]:
    """Return a list of problems; an empty list means the answer is grounded.

    system_text: text produced by the retrieval system itself (for example "'DJ15104'
    is close to DJ151041"). Its tokens may be repeated. Tokens the customer typed are
    NOT allowed, so an injected value cannot be echoed back as a part number."""
    problems: list[str] = []
    text = answer.strip()
    if not text:
        return ["empty answer"]

    allowed_tokens = {t.upper() for t in _ALNUM.findall(_record_text(records) + " " + system_text)}
    for match in _PN_LIKE.findall(text):
        if match.upper() not in allowed_tokens:
            problems.append(f"part-number-like value not in retrieved records: {match}")

    # Record count, 0..n for list numbering, and the system-computed total quantity.
    allowed_numbers: set[str] = {str(i) for i in range(0, len(records) + 1)}
    allowed_numbers.add(str(sum(r.quantity for r in records)))
    for r in records:
        allowed_numbers.update(
            str(v) for v in (r.quantity, r.source_pdf_page, r.diagram_reference,
                             r.serial_number, r.assembly_number)
        )
    # Numbers that appear inside descriptions (e.g. 80/100-17, M10X1.5) are allowed.
    description_numbers = set(_NUMBER.findall(" ".join(r.description for r in records)))
    for number in _NUMBER.findall(text):
        if number in allowed_numbers or number in description_numbers:
            continue
        if number.upper() in allowed_tokens:  # whole-token numbers: part numbers, "125"
            continue
        problems.append(f"number not supported by retrieved records: {number}")

    for r in records:
        if r.part_number not in text:  # case-sensitive: original spelling must survive
            problems.append(f"missing or altered part number: {r.part_number}")
    if records and QUANTITY in intents:
        for r in records:
            if str(r.quantity) not in text:
                problems.append(f"quantity {r.quantity} for {r.part_number} not stated")
    if records and PAGE in intents:
        for r in records:
            if str(r.source_pdf_page) not in text:
                problems.append(f"page {r.source_pdf_page} for {r.part_number} not stated")

    if COMPATIBILITY in intents and _AFFIRMATIVE_COMPAT.search(text):
        problems.append("answer appears to assert compatibility, which the data does not support")
    return problems
