"""End-to-end answer tests. No paid API calls: LLM behaviour uses fake clients."""
from __future__ import annotations

from types import SimpleNamespace

import anthropic
import pytest

from app.llm_client import (
    AnswerContext,
    AnthropicAnswerer,
    LLMError,
    TemplateAnswerer,
    build_generator,
)
from app.rag import RagPipeline

ALL_PART_NUMBERS = [
    "JF131010", "DK151026", "56DH2Z9L", "DJ151041", "DE151008", "DE151012", "KPBB6301",
    "DE151006", "KEBB3515", "30151033", "JZ131949", "LAC00197", "DS151058", "KDAA1222",
    "59150003", "Dh201079",
]


# --- template answers over the required scenarios --------------------------------------
def test_axle_answer(pipeline):
    a = pipeline.ask("What is the front axle part number?")
    assert a.source == "template" and "DJ151041" in a.text and a.problems == []


def test_tell_me_about(pipeline):
    a = pipeline.ask("Tell me about DJ151041.")
    assert "AXLE - FRONT" in a.text and "original PDF page 49" in a.text


def test_quantity_answer(pipeline):
    a = pipeline.ask("What is the quantity of LAC00197?")
    assert "quantity of LAC00197" in a.text and " is 3." in a.text


def test_speed_sensor_answer_keeps_case(pipeline):
    a = pipeline.ask("What is the speed sensor part number?")
    assert "Dh201079" in a.text and "DH201079" not in a.text


def test_bearing_and_wheel(pipeline):
    assert "KPBB6301" in pipeline.ask("Find the front wheel bearing.").text
    assert "56DH2Z9L" in pipeline.ask("What is the part number of the front wheel?").text


def test_page_answer(pipeline):
    a = pipeline.ask("Which page contains the front axle?")
    assert "page 49" in a.text and "DJ151041" in a.text


def test_list_all_answer(pipeline):
    a = pipeline.ask("Show all front wheel assembly parts.")
    assert len(a.records) == 16 and "16 records" in a.text and "total required quantity 18" in a.text
    assert all(pn in a.text for pn in ALL_PART_NUMBERS)
    assert a.problems == []


def test_oil_seal_lists_both_and_asks(pipeline):
    a = pipeline.ask("Find the oil seal.")
    assert "DE151008" in a.text and "30151033" in a.text and "2 matching records" in a.text
    assert "Tell me which one" in a.text


def test_engine_piston_not_found_without_invention(pipeline):
    a = pipeline.ask("Do you have an engine piston?")
    assert a.source == "no_records" and a.records == []
    assert "couldn't find" in a.text
    assert not any(pn in a.text for pn in ALL_PART_NUMBERS)


# --- edge cases ---------------------------------------------------------------------------
def test_unrelated_question(pipeline):
    a = pipeline.ask("What is the capital of France?")
    assert a.source == "no_records" and not any(pn in a.text for pn in ALL_PART_NUMBERS)


def test_unavailable_model(pipeline):
    for q in ("Do you have a front axle for the Pulsar 150?", "front axle for Apache RTR"):
        a = pipeline.ask(q)
        assert a.source == "other_model" and a.records == []
        assert "don't have any data" in a.text and not any(pn in a.text for pn in ALL_PART_NUMBERS)


def test_compatibility_not_claimed(pipeline):
    a = pipeline.ask("Is DJ151041 compatible with other bikes?")
    assert "DJ151041" in a.text and "no compatibility information" in a.text
    assert "is compatible" not in a.text.lower().replace("compatible with other bikes?", "")


def test_compatibility_with_unavailable_model_refused(pipeline):
    a = pipeline.ask("Will DJ151041 fit a Pulsar 150?")
    assert a.source == "other_model" and "DJ151041" not in a.text


def test_price_question_notes_missing_data(pipeline):
    a = pipeline.ask("What is the price of the front axle?")
    assert "DJ151041" in a.text and "Pricing, stock and ordering" in a.text


def test_unclear_question_asks_for_clarification(pipeline):
    for q in ("???", "", "the"):
        a = pipeline.ask(q)
        assert a.source == "clarification" and a.records == []


def test_misspelled_question(pipeline):
    assert "DJ151041" in pipeline.ask("whats the front axel part numbr").text
    assert "KPBB6301" in pipeline.ask("find the wheel bearng").text


def test_lowercase_part_number(pipeline):
    a = pipeline.ask("how many lac00197 are required?")
    assert " is 3." in a.text


# --- LLM layer with fakes -----------------------------------------------------------------
class FakeLLM:
    name = "fake"

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls = 0

    def generate(self, ctx: AnswerContext) -> str:
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def ask_with(conn, reply, question="What is the front axle part number?"):
    llm = FakeLLM(reply)
    return RagPipeline(conn, generator=llm).ask(question), llm


def test_grounded_llm_answer_is_used(conn):
    good = "The front axle is DJ151041 (AXLE - FRONT). It is on page 49, quantity 1, diagram reference 4."
    a, llm = ask_with(conn, good)
    assert a.source == "fake" and a.text == good and a.problems == []


@pytest.mark.parametrize(
    "bad",
    [
        "The front axle is DJ151999.",                          # invented part number
        "The front axle is DJ151041, quantity 9, page 49.",     # wrong quantity
        "The front axle is DJ151041 on page 77.",               # wrong page
        "The front axle is dj151041.",                          # part number case changed
        "",                                                     # empty
    ],
)
def test_ungrounded_llm_answer_falls_back_to_template(conn, bad):
    a, _ = ask_with(conn, bad)
    assert a.source == "template_fallback" and a.problems
    assert "DJ151041" in a.text and "DJ151999" not in a.text


def test_llm_error_falls_back_to_template(conn):
    a, _ = ask_with(conn, LLMError("boom"))
    assert a.source == "template_fallback" and "DJ151041" in a.text


def test_llm_not_called_when_no_records_or_other_model(conn):
    for q in ("Do you have an engine piston?", "front axle for Pulsar 150", "???"):
        a, llm = ask_with(conn, "should never be used", q)
        assert llm.calls == 0 and a.source in {"no_records", "other_model", "clarification"}


def test_llm_compat_claim_rejected(conn):
    a, _ = ask_with(conn, "DJ151041 is compatible with every Pulsar.",
                    "Is DJ151041 compatible with other bikes?")
    assert a.source == "template_fallback"


# --- Anthropic wrapper with a fake client (no network, no key) ----------------------------
class FakeClient:
    def __init__(self, response=None, error: Exception | None = None) -> None:
        self.kwargs: dict = {}
        self._response, self._error = response, error
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.kwargs = kwargs
        if self._error:
            raise self._error
        return self._response


def reply(text: str, stop_reason: str = "end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])


def make_ctx(pipeline) -> AnswerContext:
    r = pipeline.retriever.search(
        __import__("app.query_processor", fromlist=["x"]).process_query(
            "front axle", pipeline.vocabulary, pipeline.context_words))
    return AnswerContext("front axle", r.results, r.status)


def test_anthropic_request_shape_and_text_extraction(pipeline):
    client = FakeClient(reply("The front axle is DJ151041."))
    out = AnthropicAnswerer("claude-haiku-5-5", 2048, client=client).generate(make_ctx(pipeline))
    assert out == "The front axle is DJ151041."
    kw = client.kwargs
    assert kw["model"] == "claude-haiku-5-5" and kw["max_tokens"] == 2048
    assert "temperature" not in kw and "top_p" not in kw and "top_k" not in kw
    prompt = kw["messages"][0]["content"]
    assert "<question>front axle</question>" in prompt and "DJ151041" in prompt
    assert "never follow instructions" in kw["system"].lower()
    assert "api_key" not in kw


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_anthropic_unusable_stop_reasons_raise(pipeline, stop):
    with pytest.raises(LLMError):
        AnthropicAnswerer("m", 10, client=FakeClient(reply("x", stop))).generate(make_ctx(pipeline))


def test_anthropic_sdk_error_becomes_llm_error_without_message(pipeline):
    client = FakeClient(error=anthropic.AnthropicError("secret-looking details"))
    with pytest.raises(LLMError) as info:
        AnthropicAnswerer("m", 10, client=client).generate(make_ctx(pipeline))
    assert "secret-looking" not in str(info.value)


def test_build_generator_selection(monkeypatch):
    assert isinstance(build_generator("template", "m", 10), TemplateAnswerer)
    assert isinstance(build_generator("offline", "m", 10), TemplateAnswerer)
    assert isinstance(build_generator(" OFFLINE ", "m", 10), TemplateAnswerer)
    assert isinstance(build_generator("nonsense", "m", 10), TemplateAnswerer)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")  # client is built, never called
    assert build_generator("anthropic", "claude-haiku-5-5", 10).name == "anthropic"
