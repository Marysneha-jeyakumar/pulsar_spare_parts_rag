"""Short customer-facing wording, derived deterministically from VALIDATED retrieval results.

The grounded answer (RagAnswer.text, written by the offline template or by Claude and checked by the
grounding validator) is kept unchanged. This module builds the text the customer actually reads in the
chat: a one- or two-sentence lead plus a few short bullets. Facts (part numbers, quantities, pages,
callouts, assemblies) are shown by the structured cards, so the lead never lists them again.

Nothing here reads free text from Claude, so the wording is identical in offline and Claude modes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.query_processor import COMPATIBILITY, UNSUPPORTED_INFO
from app.retrieval import OUTCOME_SUGGESTION, RetrievedPart

NOTE_COMPATIBILITY = "The catalogue has no compatibility information, so I can't confirm that a part fits another model."
NOTE_UNSUPPORTED = "Prices, stock and ordering are not in the catalogue."

NOT_FOUND = "I couldn't find that part in the available catalogue."
SELECT = "Please select the part you need."


@dataclass
class Presentation:
    lead: str
    bullets: list[str] = field(default_factory=list)


def _q(text: str) -> str:
    return f"“{text}”"


_RE_READ = re.compile(r"^I read '(.+)' as '(.+)'$")
_RE_RELATED = re.compile(r"^'(.+)' is only a related term for '(.+)', not an equivalent$")
_RE_NO_RECORD = re.compile(r"^no record contains '(.+)'$")
_RE_NO_INFO = re.compile(r"^the catalogue gives no (.+) information for this part$")
_RE_NOT_PN = re.compile(r"^'(.+)' is not a catalogue part number; it is close to .+$")


def friendly_reason(reason: str) -> str | None:
    """A short customer wording for one retrieval reason, or None for internal-only reasons."""
    if m := _RE_READ.match(reason):
        return f"I read {_q(m.group(1))} as {_q(m.group(2))}."
    if m := _RE_RELATED.match(reason):
        return f"{_q(m.group(1))} is a related term for {_q(m.group(2))}, not an exact equivalent."
    if m := _RE_NO_RECORD.match(reason):
        return f"No catalogue record mentions {_q(m.group(1))}."
    if m := _RE_NO_INFO.match(reason):
        return f"The catalogue does not state {m.group(1)} for this part."
    if m := _RE_NOT_PN.match(reason):
        return f"{_q(m.group(1))} is not a catalogue part number."
    if reason.startswith("the match is based on meaning only"):
        return "This match is based on meaning only, not on matching words."
    return None  # e.g. "assembly 28: ..." or "assembly_needed": internal


def _terms(analysis, records: list[RetrievedPart]) -> str:
    """The customer's own words that the results actually contain ("oil seal", not "I need an")."""
    seen = set(re.findall(r"[a-z0-9]+", " ".join(f"{r.description} {r.assembly_name}" for r in records).lower()))
    words = [w for w in dict.fromkeys(re.findall(r"[a-z0-9]+", analysis.normalized)) if w in seen]
    return " ".join(words) or " ".join(analysis.content_terms)


def _intent_notes(intents) -> list[str]:
    notes = []
    if COMPATIBILITY in intents:
        notes.append(NOTE_COMPATIBILITY)
    if UNSUPPORTED_INFO in intents:
        notes.append(NOTE_UNSUPPORTED)
    return notes


MAX_OWN_TEXT_CHARS = 160


def generator_text_fits(text: str, records: list[RetrievedPart], outcome: str) -> bool:
    """May a generator's (already grounded) text be shown as the lead? Only for ONE confident record, and
    only if it is short: at most two sentences, no lists, no line breaks. Everything else (several
    records, suggestions) gets the deterministic summary so the wording is always short and consistent."""
    text = (text or "").strip()
    if outcome != "confident" or len(records) != 1 or not text:
        return False
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
    return len(text) <= MAX_OWN_TEXT_CHARS and len(sentences) <= 2 and not re.search(r"[\n|]", text)


def present_records(records: list[RetrievedPart], retrieval, analysis) -> Presentation:
    """Lead and bullets for a reply that has database records (cards are shown separately)."""
    n = len(records)
    total = max(retrieval.total_candidates, n)
    bullets: list[str] = []
    distinct = len({r.part_number for r in records})

    if retrieval.outcome == OUTCOME_SUGGESTION:
        reasons = [f for f in (friendly_reason(r) for r in retrieval.reasons) if f]
        bullets.extend(dict.fromkeys(reasons))
        if retrieval.unsupported_qualifiers:
            lead = "I can't confirm that exact requirement."
            bullets.append("The closest listed part is not a confirmed match." if n == 1
                           else "The closest listed parts are not confirmed matches.")
        elif n == 1:
            lead = "Possible match:"
            bullets.append("Please confirm this is the part you need.")
        else:
            lead = "I couldn't find an exact match. These are possible matches."
            bullets.append("Please select the one you meant, or say none of them.")
        return Presentation(lead, bullets + _intent_notes(analysis.intents))

    if retrieval.status == "assembly_listing":
        first = records[0]
        lead = f"{first.assembly_name} has {n} parts."
    elif distinct == 1 and n > 1:
        lead = f"This part is used in {n} assemblies."
    elif n == 1:
        lead = "Here is the part I found."
    else:
        words = _terms(analysis, records)
        about = f" for {_q(words)}" if words else ""
        if total > n:
            lead = f"I found {total} matches{about}. Showing the best {n}.\nAdd the assembly name to narrow it down."
        else:
            lead = f"I found {n} matches{about}.\n{SELECT}"
    bullets.extend(f"I read {_q(m.split(chr(39))[1])} as {_q(m.split(chr(39))[3])}." for m in retrieval.notes
                   if m.count("'") >= 4)
    return Presentation(lead, bullets + _intent_notes(analysis.intents))


def present_no_records(analysis, retrieval) -> Presentation:
    bullets = []
    for asked, found in (retrieval.conflicts if retrieval else []):
        bullets.append(f"The catalogue lists this part as {_q(found)}, not {_q(asked)}.")
    return Presentation(NOT_FOUND, bullets + _intent_notes(analysis.intents))


def present_other_model(info, other_model: str) -> Presentation:
    return Presentation(f"I don't have {other_model} parts.",
                        [f"My catalogue covers only the {info.model_name}.",
                         "I can't say whether any part fits another motorcycle."])


def present_clarification(choices: list[tuple[int, str]] | None, assembly_needed: bool = False) -> Presentation:
    if choices:
        return Presentation("Which assembly do you mean?\nPlease select one.")
    if assembly_needed:
        return Presentation("Which assembly do you want to see?",
                            ["Give an assembly name, for example “Front Wheel Assembly”."])
    return Presentation("Which part do you need?", ["Give a part name or a part number."])
