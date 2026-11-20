"""Pure unit tests: no database, model or network."""
from app.query_processor import (
    COMPATIBILITY,
    LISTING,
    PAGE,
    QUANTITY,
    UNSUPPORTED_INFO,
    detect_other_model,
    normalize_part_number,
    process_query,
)

VOCAB = frozenset(
    "axle front wheel bearing ball seal oil sensor speed assy tyre valve tubeless "
    "spacer assembly circlip internal disc brake dia bolt socket step nut washer "
    "plain small plate drive for speedometer gear".split()
)
CONTEXT = frozenset({"front", "wheel", "assembly", "disc", "brake", "pulsar"})


def analyse(q: str):
    return process_query(q, VOCAB, CONTEXT)


def test_normalize_part_number():
    assert normalize_part_number("Dh201079") == "DH201079"
    assert normalize_part_number("dj-151041") == "DJ151041"
    assert normalize_part_number(" lac 00197 ") == "LAC00197"


def test_part_number_candidates_case_insensitive():
    for q in ("dj151041", "DJ151041", "Tell me about dj151041."):
        assert "DJ151041" in analyse(q).part_number_candidates


def test_part_number_with_separator():
    assert "DH201079" in analyse("dh-201079").part_number_candidates
    assert "DH201079" in analyse("dh 201079").part_number_candidates


def test_no_false_part_number_from_words():
    a = analyse("what is the front axle part number?")
    assert a.part_number_candidates == ()


def test_content_and_context_terms():
    a = analyse("Find the front wheel bearing")
    assert a.content_terms == ("bearing",)
    assert set(a.context_terms) == {"front", "wheel"}


def test_typo_correction():
    assert analyse("front axel").content_terms == ("axle",)
    assert analyse("bearng").content_terms == ("bearing",)
    assert analyse("sensr").content_terms == ("sensor",)


def test_unrelated_word_not_force_corrected():
    # "measuring" must not be "corrected" into "bearing".
    assert "bearing" not in analyse("wheel speed measuring device").search_terms


def test_synonym_and_plural():
    assert analyse("tire").content_terms == ("tyre",)
    assert analyse("oil seals").content_terms == ("oil", "seal")


def test_intents():
    assert QUANTITY in analyse("What is the quantity of LAC00197?").intents
    assert QUANTITY in analyse("how many bolts are needed").intents
    assert PAGE in analyse("Which page contains the front axle?").intents
    assert LISTING in analyse("Show all front wheel assembly parts").intents
    assert COMPATIBILITY in analyse("Is DJ151041 compatible with my bike?").intents
    assert UNSUPPORTED_INFO in analyse("what is the price of the axle").intents


def test_other_model_detection():
    assert detect_other_model("front axle for pulsar 150") == "Pulsar 150"
    assert detect_other_model("axle for apache rtr") == "Apache"
    assert detect_other_model("front axle for pulsar ns200") == "Pulsar NS200"
    assert detect_other_model("axle for pulsar n 125") is None
    assert detect_other_model("axle for pulsar") is None


def test_empty_and_unrelated_signal():
    assert not analyse("???").has_search_signal
    assert not analyse("").has_search_signal
