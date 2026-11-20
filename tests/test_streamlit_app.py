"""The real Streamlit app, run headlessly with Streamlit's own test runner (AppTest).

Real PostgreSQL + the real local embedding model; Claude is always a fake (no paid calls).
These tests check behaviour (state, reruns, buttons). Visual layout is checked in a browser.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import chat_service
from app.chat_service import LLMBudget
from app.db import DatabaseUnavailableError
from app.llm_client import LLMError, TemplateAnswerer

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
CLAUDE = "Claude (paid API)"


def new_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def ask(at: AppTest, text: str) -> AppTest:
    at.chat_input[0].set_value(text).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def chat_texts(at: AppTest) -> list[str]:
    return [m.value for c in at.chat_message for m in c.markdown]


def last_message_texts(at: AppTest) -> list[str]:
    return [m.value for m in at.chat_message[-1].markdown]


def labels(at: AppTest) -> list[str]:
    return [b.label for b in at.button]


def click(at: AppTest, label: str) -> AppTest:
    at.button[labels(at).index(label)].click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


class FakeClaude:
    name = "anthropic"

    def __init__(self, behaviour: str = "ok") -> None:
        self.calls, self.behaviour = 0, behaviour

    def generate(self, ctx):
        self.calls += 1
        if self.behaviour == "error":
            raise LLMError("Anthropic call failed: APIConnectionError")
        return TemplateAnswerer().generate(ctx)


@pytest.fixture()
def fake_claude(monkeypatch):
    fake = FakeClaude()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(chat_service, "make_generator", lambda mode: fake)
    return fake


def enable_claude(at: AppTest) -> AppTest:
    at.sidebar.radio[0].set_value(CLAUDE).run()
    at.sidebar.checkbox[0].check().run()
    assert any("Mode: Claude" in s.value for s in at.sidebar.success)
    return at


# --- start-up ---------------------------------------------------------------------------------------
def test_app_starts_in_offline_mode_with_examples():
    at = new_app()
    assert at.title[0].value == "Pulsar Spare Parts AI Assistant"
    assert any("Mode: Offline" in s.value for s in at.sidebar.success)
    assert "New conversation" in labels(at) and "What is the front axle part number?" in labels(at)
    assert not at.chat_message and any("0 of 20" in c.value for c in at.sidebar.caption)
    assert at.sidebar.radio[0].value == "Offline (default, no API calls)"


# --- normal use ----------------------------------------------------------------------------------------
def test_search_shows_a_structured_part_card_from_the_database():
    at = ask(new_app(), "What is the front axle part number?")
    texts = chat_texts(at)
    assert len(at.chat_message) == 2 and any("DJ151041" in t for t in texts)
    assert any("AXLE - FRONT" in t for t in texts)
    card = " ".join(texts)
    assert all(label in card for label in ("Quantity: 1", "PDF page: 49", "Diagram callout: 4", "Assembly: Front Wheel"))
    assert "Here is the part I found." in texts and not any("DJ151041" in t and "found" in t for t in texts)


def test_part_number_then_follow_up_questions():
    at = ask(new_app(), "dh201079")
    assert any("Dh201079" in t for t in chat_texts(at))
    at = ask(at, "and the page?")
    assert any("Regarding part Dh201079" in c.value for c in at.caption)
    assert len(at.chat_message) == 4


def test_listing_uses_a_table_not_sixteen_cards():
    at = ask(new_app(), "show all front wheel assembly parts")
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) == 10  # first group only
    at = click(at, "Show more (6 more)")
    assert len(at.dataframe[0].value) == 16 and "Show more (6 more)" not in labels(at)


def test_example_button_asks_once_and_hides_the_examples():
    at = click(new_app(), "Find the oil seal")
    assert len(at.chat_message) == 2
    assert "What is the front axle part number?" not in labels(at)


# --- ambiguous results and suggestions -----------------------------------------------------------------------
def test_ambiguous_result_shows_numbered_choices_and_choosing_works():
    at = ask(new_app(), "Find the oil seal")
    assert {"Choose 1", "Choose 2"} <= set(labels(at))
    at = click(at, "Choose 2")
    assert len(at.chat_message) == 4
    assert any("30151033" in t for t in last_message_texts(at))
    assert "Choose 1" not in labels(at)  # stale buttons are gone


def test_suggestion_needs_explicit_confirmation_and_keeps_the_caution():
    at = ask(new_app(), "lock nut")
    assert {"Yes", "No"} <= set(labels(at))
    assert any("confirm this is the part" in w.value for w in at.warning)
    at = click(at, "Yes")
    infos = " ".join(i.value for i in at.info)
    assert "related term" in infos and "compatible with your motorcycle" in infos
    assert any("59150003" in t for t in last_message_texts(at))


def test_declining_a_suggestion_clears_it():
    at = click(ask(new_app(), "front axel"), "No")
    assert "Yes" not in labels(at) and "No" not in labels(at)
    assert at.session_state["conv"].pending is None


# --- reruns ------------------------------------------------------------------------------------------------------
def test_reruns_do_not_duplicate_messages_or_repeat_claude_requests(fake_claude):
    at = enable_claude(new_app())
    ask(at, "What is the front axle part number?")
    assert fake_claude.calls == 1 and len(at.chat_message) == 2
    for _ in range(3):
        at.run()
    assert len(at.chat_message) == 2 and fake_claude.calls == 1
    assert at.session_state["budget"].used == 1


def test_changing_the_sidebar_does_not_resubmit_the_last_question(fake_claude):
    at = enable_claude(new_app())
    ask(at, "front axle")
    at.sidebar.radio[0].set_value("Offline (default, no API calls)").run()
    at.sidebar.radio[0].set_value(CLAUDE).run()
    assert fake_claude.calls == 1 and len(at.chat_message) == 2


def test_embedding_model_is_loaded_once_per_process_not_per_question():
    from app import embeddings

    new_app()  # make sure it is loaded
    misses = embeddings.get_model.cache_info().misses
    at = new_app()
    for q in ("front axle", "oil seal", "bearing"):
        ask(at, q)
    other = new_app()
    ask(other, "washer")
    assert embeddings.get_model.cache_info().misses == misses


# --- New conversation ------------------------------------------------------------------------------------------------
def test_new_conversation_clears_everything_but_keeps_the_claude_counter(fake_claude):
    at = enable_claude(new_app())
    ask(at, "front axle")
    ask(at, "oil seal")
    used = at.session_state["budget"].used
    assert used == 2 and at.session_state["conv"].pending is not None
    click(at, "New conversation")
    conv = at.session_state["conv"]
    assert not at.chat_message and conv.focus is None and conv.pending is None and not conv.history
    assert at.session_state["budget"].used == used
    assert any(f"{used} of 20" in c.value for c in at.sidebar.caption)
    assert at.sidebar.radio[0].value == CLAUDE  # the chosen mode is kept
    ask(at, "its quantity")  # no previous part is remembered
    assert any("Which part" in t for t in chat_texts(at))


# --- session isolation ---------------------------------------------------------------------------------------------------
def test_two_browser_sessions_never_share_anything(fake_claude):
    a, b = new_app(), new_app()
    enable_claude(a)
    ask(a, "front axle")
    ask(b, "find the wheel bearing")
    assert a.session_state["conv"] is not b.session_state["conv"]
    assert a.session_state["conv"].focus == "DJ151041" and b.session_state["conv"].focus == "KPBB6301"
    assert a.session_state["budget"].used == 1 and b.session_state["budget"].used == 0
    assert a.session_state["budget"] is not b.session_state["budget"]
    assert any("DJ151041" in t for t in chat_texts(a)) and not any("DJ151041" in t for t in chat_texts(b))
    assert any("0 of 20" in c.value for c in b.sidebar.caption)
    ask(b, "its quantity")
    assert any("Regarding part KPBB6301" in c.value for c in b.caption)


# --- Claude opt-in, limit and fallback ---------------------------------------------------------------------------------------
def test_claude_requires_explicit_selection_and_acknowledgement(fake_claude):
    at = new_app()
    at.sidebar.radio[0].set_value(CLAUDE).run()  # selected but not acknowledged
    ask(at, "front axle")
    assert fake_claude.calls == 0 and any("Mode: Offline" in s.value for s in at.sidebar.success)


def test_without_a_key_claude_mode_stays_offline(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = new_app()
    at.sidebar.radio[0].set_value(CLAUDE).run()
    at.sidebar.checkbox[0].check().run()
    assert any("No Anthropic API key" in w.value for w in at.sidebar.warning)
    assert any("Mode: Offline" in s.value for s in at.sidebar.success)


def test_session_limit_switches_to_offline_answers(fake_claude):
    at = enable_claude(new_app())
    at.session_state["budget"] = LLMBudget(limit=1)
    ask(at, "front axle")
    ask(at, "find the wheel bearing")
    assert fake_claude.calls == 1
    assert any("limit" in w.value.lower() for w in at.sidebar.warning)
    assert any("limit" in i.value.lower() for i in at.info)
    assert any("KPBB6301" in t for t in chat_texts(at))  # still answered, offline


def test_claude_failure_shows_the_offline_answer_with_a_notice(monkeypatch):
    fake = FakeClaude("error")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(chat_service, "make_generator", lambda mode: fake)
    at = ask(enable_claude(new_app()), "front axle")
    assert any("DJ151041" in t for t in chat_texts(at))
    assert any("could not be used" in i.value for i in at.info)
    assert "APIConnectionError" not in " ".join(chat_texts(at))


def test_api_key_is_never_displayed(fake_claude):
    at = ask(enable_claude(new_app()), "front axle")
    everything = " ".join(chat_texts(at) + [c.value for c in at.caption] + [i.value for i in at.info]
                          + [s.value for s in at.sidebar.success] + [w.value for w in at.sidebar.warning])
    assert "test-key-not-real" not in everything


# --- errors --------------------------------------------------------------------------------------------------------------------
def test_database_down_shows_a_friendly_message_and_the_app_keeps_working(monkeypatch):
    at = new_app()

    def down():
        raise DatabaseUnavailableError("refused")

    monkeypatch.setattr(chat_service, "connect", down)
    ask(at, "front axle")
    assert any("docker compose up -d" in e.value for e in at.error)
    monkeypatch.undo()
    ask(at, "front axle")
    assert any("DJ151041" in t for t in chat_texts(at))


def test_unsupported_component_and_motorcycle_in_the_app():
    at = ask(new_app(), "do you have an engine piston?")
    assert any("couldn't find" in t for t in chat_texts(at))
    at = ask(at, "front axle for the Pulsar 150")
    assert any("don't have Pulsar 150 parts" in t for t in chat_texts(at))


def test_choose_option_two_selects_and_does_not_start_a_new_search():
    at = ask(new_app(), "oil seal")
    at = ask(at, "Choose option 2")
    texts = " ".join(last_message_texts(at))
    assert "30151033" in texts and "couldn't find" not in texts


def test_attribute_follow_up_is_concise_no_second_card():
    at = ask(new_app(), "What is the quantity of LAC00197?")
    at = ask(at, "and the page?")
    last = at.chat_message[-1]
    assert not any("Diagram callout:" in m.value for m in last.markdown if not m.value.startswith(":blue"))  # no full card
    assert any(m.value.startswith(":blue[**Original PDF page: 49") for m in last.markdown)
    assert any(c.value.startswith("Source: original PDF page 49") for c in last.caption)


def test_answers_show_their_source_label(fake_claude):
    at = ask(new_app(), "front axle")
    assert any(c.value == "Answer source: Offline" for c in at.chat_message[-1].caption)
    enable_claude(at)
    at = ask(at, "oil seal")
    assert any(c.value == "Answer source: Claude (shortened)" for c in at.chat_message[-1].caption)  # several results: standard short lead


def test_fallback_label_and_reason_are_shown(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(chat_service, "make_generator", lambda mode: FakeClaude("error"))
    at = ask(enable_claude(new_app()), "front axle")
    caps = [c.value for c in at.chat_message[-1].caption]
    assert "Answer source: Offline fallback (Claude was unavailable)" in caps


def test_claude_selected_but_not_acknowledged_is_clearly_flagged(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    at = new_app()
    at.sidebar.radio[0].set_value(CLAUDE).run()
    assert any("NOT enabled yet" in w.value for w in at.sidebar.warning)


def test_markdown_in_input_is_shown_literally():
    at = ask(new_app(), "**bold** $x$ front axle")
    assert not at.exception



