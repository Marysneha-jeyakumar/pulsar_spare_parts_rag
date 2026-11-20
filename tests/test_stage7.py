"""Stage 7: short customer wording, numbered/paged results, unsupported motorcycles, conservative
rejection, quarantined part numbers and diagram integrity. Claude is always a mock (no paid calls)."""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import chat_service, diagrams
from app.chat_service import MODE_ANTHROPIC, MODE_OFFLINE, LLMBudget, respond
from app.conversation import AMBIGUOUS, ANSWER, CLARIFY, REFUSAL, SUGGESTION, ConversationState
from app.llm_client import LLMError, TemplateAnswerer
from app.presenter import friendly_reason, generator_text_fits

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
PN_LIKE = re.compile(r"\b(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{6,12}\b")

pytestmark = pytest.mark.full_catalogue


def chat(state, text, mode=MODE_OFFLINE, budget=None):
    return respond(state, text, mode=mode, budget=budget or LLMBudget())


def lead_ok(reply):
    """Short, no part-number list, no repeated card facts."""
    blob = reply.text + " " + " ".join(reply.bullets)
    assert not PN_LIKE.findall(blob), blob
    assert len(reply.text) <= 140 and reply.text.count(".") <= 3
    return True


# ---------------------------------------------------------------- short wording
def test_nine_oil_seals_get_a_short_lead_and_numbered_records():
    reply = chat(ConversationState(), "I need an oil seal.")
    assert reply.kind == AMBIGUOUS and len(reply.records) == 9
    assert reply.text == "I found 9 matches for “oil seal”.\nPlease select the part you need."
    assert lead_ok(reply)


def test_single_part_lead_does_not_repeat_the_card():
    reply = chat(ConversationState(), "front axle")
    assert reply.kind == ANSWER and reply.text == "Here is the part I found." and lead_ok(reply)


def test_two_matches_are_numbered_and_selectable_by_number_ordinal_and_part_number():
    for pick in ("2", "the second one", "choose option 2"):
        state = ConversationState()
        first = chat(state, "find the oil seal")
        assert first.kind == AMBIGUOUS
        reply = chat(state, pick)
        assert [r.part_number for r in reply.records] == [first.records[1].part_number], pick


def test_large_result_is_capped_and_says_so():
    reply = chat(ConversationState(), "clutch")
    assert len(reply.records) == 12 and "Showing the best 12" in reply.text and lead_ok(reply)


def test_attribute_follow_up_is_one_fact_not_a_card():
    state = ConversationState()
    chat(state, "what is the quantity of LAC00197")
    reply = chat(state, "and the page?")
    assert reply.compact and reply.text == "" and reply.highlight == ("page",)


def test_related_term_suggestion_is_short_and_flagged():
    reply = chat(ConversationState(), "do you have a snap ring?")
    assert reply.kind == SUGGESTION and reply.text == "I couldn't find an exact match. These are possible matches."
    assert any("related term" in b and "not an exact equivalent" in b for b in reply.bullets)
    assert not any("compatible" in b.lower() for b in reply.bullets) and lead_ok(reply)


def test_no_result_is_one_plain_sentence():
    reply = chat(ConversationState(), "do you have a turbocharger?")
    assert reply.kind == REFUSAL and reply.text == "I couldn't find that part in the available catalogue."
    assert not reply.records


def test_front_rear_conflict_gets_a_short_reason():
    reply = chat(ConversationState(), "rear axle")
    assert reply.kind == REFUSAL and any("not “rear”" in b for b in reply.bullets)


def test_shared_part_lead_and_one_card_per_assembly():
    reply = chat(ConversationState(), "bearing ball c3 clearances")
    assert reply.text == "This part is used in 3 assemblies." and len(reply.records) == 3


def test_assembly_choice_is_numbered_and_selectable():
    state = ConversationState()
    first = chat(state, "show all parts of the cover")
    assert first.kind == CLARIFY and first.options == ["Cover Clutch", "Cover Magneto"]
    reply = chat(state, "2")
    assert reply.text == "Cover Magneto has 9 parts." and {r.assembly_number for r in reply.records} == {13}


def test_friendly_reasons_never_leak_internal_text():
    assert friendly_reason("assembly 28: Front Wheel Assembly") is None and friendly_reason("assembly_needed") is None
    assert friendly_reason("no record contains 'wheel'") == "No catalogue record mentions “wheel”."


# ---------------------------------------------------------------- Claude (mock) uses the same policy
class MockClaude:
    name = "anthropic"

    def __init__(self, behaviour="listing"):
        self.behaviour, self.calls = behaviour, 0

    def generate(self, ctx):
        self.calls += 1
        if self.behaviour == "error":
            raise LLMError("Anthropic call failed: APIConnectionError")
        # grounded but long: names every part number in one paragraph (the old behaviour)
        return "Matches: " + ", ".join(f"{r.part_number} ({r.description})" for r in ctx.records) + ". Which one?"


def mocked(monkeypatch, behaviour="listing"):
    mock = MockClaude(behaviour)
    monkeypatch.setattr(chat_service, "make_generator", lambda mode: mock)
    return mock


def test_claude_long_list_is_replaced_by_the_short_lead(monkeypatch):
    mock = mocked(monkeypatch)
    reply = chat(ConversationState(), "I need an oil seal.", MODE_ANTHROPIC)
    assert mock.calls == 1 and reply.source == "anthropic" and reply.source_label == "Claude (shortened)"
    assert reply.text == "I found 9 matches for “oil seal”.\nPlease select the part you need." and lead_ok(reply)
    assert len(reply.records) == 9


def test_claude_failure_falls_back_to_the_same_short_lead(monkeypatch):
    mocked(monkeypatch, "error")
    budget = LLMBudget()
    reply = chat(ConversationState(), "I need an oil seal.", MODE_ANTHROPIC, budget)
    assert reply.source == "template_fallback" and reply.source_label == "Offline fallback" and budget.used == 1
    assert reply.text.startswith("I found 9 matches") and lead_ok(reply)


def test_generator_text_is_used_only_when_short_for_one_confident_record():
    class R:
        part_number = "DJ151041"

    assert generator_text_fits("DJ151041 is AXLE - FRONT.", [R()], "confident")
    assert not generator_text_fits("DJ151041 is AXLE - FRONT.", [R(), R()], "confident")
    assert not generator_text_fits("DJ151041 is AXLE - FRONT.", [R()], "suggestion")
    assert not generator_text_fits("x" * 200, [R()], "confident")
    assert not generator_text_fits("One.\nTwo.", [R()], "confident")


# ---------------------------------------------------------------- unsupported motorcycles
@pytest.mark.parametrize("question", [
    "front brake pad for a Honda CB500", "do you have a chain for my Yamaha R15", "Suzuki Gixxer clutch plate",
    "Kawasaki Ninja air filter", "KTM Duke 200 front axle", "Royal Enfield Bullet piston", "front axle for the Pulsar 150",
    "Honda front axle DJ151041",
])
def test_unsupported_models_never_get_pulsar_parts(question):
    reply = chat(ConversationState(), question)
    assert reply.kind == REFUSAL and not reply.records
    assert reply.text.startswith("I don't have ") and any("N-125" in b for b in reply.bullets)
    assert not any("fits" in b.lower() and "can't" not in b.lower() for b in reply.bullets)


def test_supported_model_and_exact_part_numbers_still_work():
    for q in ("front axle for the Pulsar N125", "tell me about DJ151041", "dj151041 pulsar n-125"):
        reply = chat(ConversationState(), q)
        assert reply.kind == ANSWER and reply.records[0].part_number == "DJ151041", q


# ---------------------------------------------------------------- conservative rejection
@pytest.mark.parametrize("question", ["fuel injector pump", "exhaust catalytic converter sensor"])
def test_mostly_unsupported_questions_are_rejected_not_suggested(question):
    reply = chat(ConversationState(), question)
    assert reply.kind == REFUSAL and not reply.records


@pytest.mark.parametrize("question, expected", [("front axel", "DJ151041"), ("hub bearing", None), ("lock nut", None)])
def test_reasonable_suggestions_are_kept(question, expected):
    reply = chat(ConversationState(), question)
    assert reply.kind == SUGGESTION and reply.records and reply.outcome == "suggestion"
    if expected:
        assert expected in [r.part_number for r in reply.records]


@pytest.mark.parametrize("question", ["steering wheel", "rear fork", "front kick starter", "internal spark plug"])
def test_remaining_hedged_suggestions_are_never_confident(question):
    reply = chat(ConversationState(), question)
    assert reply.kind in (SUGGESTION, REFUSAL) and reply.outcome != "confident"


# ---------------------------------------------------------------- quarantined records
QUARANTINED = ["39099906", "JG131220", "KACG0830"]


@pytest.mark.parametrize("pn", QUARANTINED)
def test_quarantined_part_numbers_say_conflicting_not_found_and_are_not_in_the_database(conn, pn):
    assert conn.execute("SELECT count(*) FROM spare_parts WHERE part_number_search = %s", (pn,)).fetchone()[0] == 0
    reply = chat(ConversationState(), f"what is the quantity of {pn}")
    assert reply.kind == REFUSAL and not reply.records and reply.text == "I can't confirm that part number."
    assert any("different descriptions" in b for b in reply.bullets)


def test_every_quarantined_row_is_still_listed_and_unresolved():
    rows = json.loads((Path(__file__).resolve().parent.parent / "data/catalogue/quarantine.json").read_text("utf-8"))
    assert len(rows) == 7 and {r["part_number"] for r in rows} == set(QUARANTINED)


# ---------------------------------------------------------------- diagram integrity
def test_page_assembly_diagram_chain_is_consistent(conn):
    extracted = json.loads(diagrams.EXTRACT_FILE.read_text("utf-8"))
    page_assembly = {p["page"]: p["assembly_number"] for p in extracted["pages"]}
    rows = conn.execute("SELECT DISTINCT ap.source_pdf_page, a.section_number FROM assembly_parts ap "
                        "JOIN assemblies a ON a.id = ap.assembly_id").fetchall()
    for page, assembly in rows:
        assert page_assembly[page] == assembly
        found = diagrams.diagram_for_page(page)
        assert found and found.assembly_number == assembly


def test_identical_pictures_only_repeat_inside_one_assembly():
    by_hash = collections.defaultdict(set)
    for e in diagrams._load()["diagrams"]:
        assert e["sha256"]
        by_hash[e["sha256"]].add(e["assembly_number"])
    assert all(len(v) == 1 for v in by_hash.values())


def test_every_assembly_has_a_diagram():
    assert {e["assembly_number"] for e in diagrams._load()["diagrams"]} == set(range(1, 49))


def test_continuation_pages_show_one_picture_with_all_pages():
    state = ConversationState()
    chat(state, "show all front wheel assembly parts")
    reply = chat(state, "show its diagram")
    assert len(reply.diagrams) == 1 and reply.diagrams[0].pages == (49, 50)
    assert "PDF pages 49, 50" in reply.text


def test_diagram_choice_is_asked_for_shared_parts_and_stays_optional():
    state = ConversationState()
    chat(state, "bearing ball c3 clearances")
    reply = chat(state, "where is this part?")
    assert reply.kind == CLARIFY and len(reply.options) == 3 and not reply.diagrams
    assert not chat(ConversationState(), "tell me about DJ151041").diagrams  # no picture unless asked


# ---------------------------------------------------------------- Streamlit: paging and cards
def new_app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def ask(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_oil_seal_shows_five_numbered_cards_then_show_more():
    at = ask(new_app(), "I need an oil seal.")
    cards = [m.value for m in at.chat_message[-1].markdown if re.match(r"\*\*\d\. ", m.value)]
    assert len(cards) == 5 and cards[0].startswith("**1. ")
    labels = [b.label for b in at.button]
    assert "Show more (4 more)" in labels and {"Choose 1", "Choose 5"} <= set(labels) and "Choose 6" not in labels
    at.button[labels.index("Show more (4 more)")].click().run()
    assert not at.exception
    cards = [m.value for m in at.chat_message[-1].markdown if re.match(r"\*\*\d\. ", m.value)]
    assert len(cards) == 9 and "Show more (4 more)" not in [b.label for b in at.button]


def test_a_card_has_the_four_structured_fields():
    at = ask(new_app(), "front axle")
    fields = [m.value for m in at.chat_message[-1].markdown if m.value.startswith("- Quantity")][0]
    assert [ln.split(":")[0] for ln in fields.split("\n")] == ["- Quantity", "- PDF page", "- Diagram callout", "- Assembly"]


def test_numbered_result_can_be_chosen_by_button_and_by_typing():
    at = ask(new_app(), "I need an oil seal.")
    at.button[[b.label for b in at.button].index("Choose 2")].click().run()
    assert not at.exception and len(at.chat_message) == 4
    at = ask(new_app(), "I need an oil seal.")
    at = ask(at, "the second one")
    assert len(at.chat_message) == 4 and not at.exception


def test_unsupported_model_in_the_app_has_no_cards():
    at = ask(new_app(), "front brake pad for a Honda CB500")
    last = at.chat_message[-1]
    assert any("I don't have Honda parts." in m.value for m in last.markdown)
    assert not any(m.value.startswith("- Quantity") for m in last.markdown)
