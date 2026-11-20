"""Original-diagram cache, diagram requests in the conversation, and the Streamlit toggle/button.

No AI-generated images exist anywhere: every picture is a crop of the original PDF page."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import chat_service, diagrams
from app.chat_service import MODE_OFFLINE, LLMBudget, respond, respond_diagram
from app.conversation import AMBIGUOUS, ANSWER, CLARIFY, DIAGRAM, ConversationState
from app.retrieval import HybridRetriever

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "streamlit_app.py")


def chat(state, text):
    return respond(state, text, mode=MODE_OFFLINE, budget=LLMBudget())


@pytest.fixture(autouse=True)
def fresh_manifest():
    diagrams.reset_cache()
    yield
    diagrams.reset_cache()


# ---------------------------------------------------------------- the cache itself
def test_manifest_matches_the_original_pdf_and_every_file_exists():
    manifest = json.loads(diagrams.MANIFEST.read_text(encoding="utf-8"))
    extracted = json.loads(diagrams.EXTRACT_FILE.read_text(encoding="utf-8"))
    assert manifest["source_sha256"] == extracted["source_sha256"] == hashlib.sha256(
        diagrams.SOURCE_PDF.read_bytes()).hexdigest()
    assert len(manifest["diagrams"]) == 83 and manifest["pages_without_diagram"] == []
    for entry in manifest["diagrams"]:
        path = diagrams.DIAGRAM_DIR / entry["file"]
        assert path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert entry["width"] > 400 and entry["height"] > 400


def test_every_database_page_has_a_diagram_of_its_own_assembly(conn):
    rows = conn.execute(
        "SELECT DISTINCT ap.source_pdf_page, a.section_number FROM assembly_parts ap "
        "JOIN assemblies a ON a.id = ap.assembly_id").fetchall()
    assert len(rows) == 83
    for page, assembly in rows:
        found = diagrams.diagram_for_page(page)
        assert found is not None and found.assembly_number == assembly


def test_diagram_for_record_never_returns_another_assemblys_picture(retriever):
    rec = retriever.exact_part_number(("DJ151041",))[0]
    assert diagrams.diagram_for_record(rec).assembly_number == rec.assembly_number
    rec.assembly_number = 1  # a mismatching record must not borrow a neighbour's picture
    assert diagrams.diagram_for_record(rec) is None


def test_chat_never_reprocesses_the_pdf(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the PDF must not be opened while chatting")

    monkeypatch.setattr(diagrams, "extract_diagrams", boom)
    monkeypatch.setattr(diagrams, "_picture_rect", boom)
    state = ConversationState()
    chat(state, "tell me about DJ151041")
    assert chat(state, "show its diagram").kind == DIAGRAM


# ---------------------------------------------------------------- conversation
def test_show_its_diagram_uses_the_conversation_context():
    state = ConversationState()
    chat(state, "what is the front axle part number?")
    reply = chat(state, "show its diagram")
    assert reply.kind == DIAGRAM and reply.diagram_requested and len(reply.diagrams) == 1
    view = reply.diagrams[0]
    assert Path(view.path).exists() and view.assembly_number == 28
    assert ("DJ151041", "AXLE - FRONT", 4) == view.parts[0] or view.parts[0][0] == "DJ151041"


def test_callout_text_never_claims_a_highlight():
    state = ConversationState()
    chat(state, "tell me about DJ151041")
    reply = chat(state, "show me the image")
    blob = (reply.text + " ".join(reply.cautions)).lower()
    assert "not highlighted" in blob or "nothing is highlighted" in blob
    assert "highlighted in" not in blob and "circled" not in blob and "marked" not in blob


def test_diagram_request_without_any_context_asks_which_part():
    reply = chat(ConversationState(), "show me the diagram")
    assert reply.kind == CLARIFY and not reply.diagrams


def test_natural_language_request_with_its_own_part_words():
    state = ConversationState()
    reply = chat(state, "show me the diagram of DJ151041")
    assert reply.kind == ANSWER and reply.diagram_requested and reply.diagrams
    assert reply.records[0].part_number == "DJ151041"


def test_where_is_this_part_follows_the_focused_part():
    state = ConversationState()
    chat(state, "tell me about DE151008")
    reply = chat(state, "where is this part located?")
    assert reply.kind == DIAGRAM and reply.diagrams[0].assembly_number == 28


def test_diagram_reference_question_is_a_fact_not_a_picture_request():
    state = ConversationState()
    chat(state, "tell me about DJ151041")
    reply = chat(state, "and the diagram reference?")
    assert reply.kind == ANSWER and not reply.diagrams and reply.records


def test_ambiguous_list_asks_which_then_shows_the_chosen_diagram():
    state = ConversationState()
    first = chat(state, "find the oil seal")
    assert first.kind == AMBIGUOUS
    ask_which = chat(state, "show the diagram")
    assert ask_which.kind == CLARIFY and not ask_which.diagrams and state.pending is not None
    reply = chat(state, "show diagram for 2")
    assert reply.kind == DIAGRAM and reply.diagrams[0].parts[0][0] == first.records[1].part_number


def test_listing_diagram_groups_parts_on_one_picture():
    state = ConversationState()
    chat(state, "show all front wheel assembly parts")
    reply = chat(state, "show its diagram")
    assert reply.kind == DIAGRAM
    assert {v.assembly_number for v in reply.diagrams} == {28}
    assert sum(len(v.parts) for v in reply.diagrams) >= 8


def test_missing_diagram_is_reported_not_invented(monkeypatch):
    monkeypatch.setattr(diagrams, "diagram_for_page", lambda page: None)
    state = ConversationState()
    chat(state, "tell me about DJ151041")
    reply = chat(state, "show its diagram")
    assert not reply.diagrams and "don't have an original diagram" in reply.text


def test_diagram_requests_cost_no_claude_calls(monkeypatch):
    budget = LLMBudget()
    state = ConversationState()
    respond(state, "tell me about DJ151041", mode=MODE_OFFLINE, budget=budget)
    respond(state, "show its diagram", mode=MODE_OFFLINE, budget=budget)
    assert budget.used == 0


def test_view_diagram_button_path_returns_that_exact_record():
    state = ConversationState()
    reply = respond_diagram(state, "DJ151041", 28)
    assert reply.kind == DIAGRAM and reply.diagrams[0].parts[0][0] == "DJ151041"
    assert state.focus == "DJ151041"
    assert respond_diagram(ConversationState(), "DJ151041", 99).kind == CLARIFY


def test_new_conversation_forgets_the_diagram_context():
    state = ConversationState()
    chat(state, "tell me about DJ151041")
    state.reset()
    assert chat(state, "show its diagram").kind == CLARIFY


@pytest.mark.full_catalogue
def test_shared_part_diagram_request_asks_which_assembly_then_shows_one_picture():
    state = ConversationState()
    chat(state, "what is the quantity of KPBF6201")
    ask_which = chat(state, "show its diagram")
    assert ask_which.kind == CLARIFY and not ask_which.diagrams and len(ask_which.options) >= 3
    assert state.pending is not None and state.pending.kind == "diagram_choice"
    reply = chat(state, "2")
    assert reply.kind == DIAGRAM and len(reply.diagrams) == 1
    assert reply.diagrams[0].assembly_number == 11  # option 2 = Crankcase LH (assemblies sorted)
    assert reply.diagrams[0].parts[0][0] == "KPBF6201"


@pytest.mark.full_catalogue
def test_diagram_request_naming_a_shared_part_asks_for_the_assembly_too():
    reply = chat(ConversationState(), "show me the diagram of KPBF6201")
    assert reply.kind == CLARIFY and len(reply.options) >= 3 and not reply.diagrams


@pytest.mark.full_catalogue
def test_callout_numbers_come_from_the_parts_table(conn):
    state = ConversationState()
    chat(state, "tell me about JZ511083")
    view = chat(state, "show its diagram").diagrams[0]
    (callout,) = conn.execute(
        "SELECT ap.diagram_callout_number FROM assembly_parts ap JOIN spare_parts sp ON sp.id = ap.spare_part_id "
        "WHERE sp.part_number = 'JZ511083'").fetchone()
    assert view.parts[0][2] == callout == 2


# ---------------------------------------------------------------- Streamlit
def new_app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def ask(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_toggle_exists_and_defaults_to_off():
    at = new_app()
    assert [t.label for t in at.toggle] == ["Show diagrams with results"]
    assert at.toggle[0].value is False
    assert not at.get("image")


def test_results_show_no_picture_until_the_toggle_is_on():
    at = ask(new_app(), "tell me about DJ151041")
    assert not at.get("image")
    at.toggle[0].set_value(True).run()
    assert not at.exception and len(at.get("image")) == 1


def test_view_diagram_button_adds_the_picture_once():
    at = ask(new_app(), "tell me about DJ151041")
    labels = [b.label for b in at.button]
    assert "View diagram" in labels
    at.button[labels.index("View diagram")].click().run()
    assert not at.exception and len(at.get("image")) == 1
    assert any("diagram" in m.lower() for m in [x.value for c in at.chat_message for x in c.markdown])
    at.run()  # a plain rerun must not add another picture or message
    assert len(at.get("image")) == 1 and len(at.chat_message) == 4


def test_typed_request_shows_the_picture_without_the_toggle():
    at = ask(ask(new_app(), "tell me about DJ151041"), "show me its image")
    assert len(at.get("image")) == 1 and at.toggle[0].value is False


def test_new_conversation_keeps_the_toggle_and_the_claude_counter():
    at = new_app()
    at.toggle[0].set_value(True).run()
    ask(at, "tell me about DJ151041")
    labels = [b.label for b in at.button]
    at.button[labels.index("New conversation")].click().run()
    assert at.toggle[0].value is True and len(at.chat_message) == 0

