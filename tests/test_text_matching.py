"""Pure tests for conservative typo handling and modifier conflicts."""
import pytest

from app.query_processor import modifier_conflicts, process_query
from app.text_matching import closest_word, near_part_numbers, osa_distance

VOCAB = frozenset(
    "axle front wheel bearing ball seal oil sensor speed assy tyre valve tubeless spacer "
    "assembly circlip internal disc brake dia bolt socket step nut washer plain small plate "
    "drive for speedometer gear".split()
)
CONTEXT = frozenset({"front", "wheel", "assembly", "disc", "brake", "pulsar"})
PART_NUMBERS = ["JF131010", "DK151026", "56DH2Z9L", "DJ151041", "DE151008", "LAC00197", "Dh201079".upper()]


def test_osa_distance_counts_swap_as_one():
    assert osa_distance("axel", "axle") == 1
    assert osa_distance("dics", "disc") == 1
    assert osa_distance("bearng", "bearing") == 1
    assert osa_distance("weather", "washer") == 2


@pytest.mark.parametrize("typo, fixed", [
    ("bearng", "bearing"), ("axel", "axle"), ("sensr", "sensor"), ("whel", "wheel"),
    ("washr", "washer"), ("cirlip", "circlip"), ("tubelss", "tubeless"), ("dics", "disc"),
    ("spacr", "spacer"), ("sockt", "socket"), ("speedometr", "speedometer"),
])
def test_genuine_typos_are_corrected(typo, fixed):
    assert closest_word(typo, sorted(VOCAB)) == fixed


@pytest.mark.parametrize("word", [
    "weather", "today", "capital", "france", "joke", "battery", "piston", "engine", "sprocket",
    "gearbox", "mirror", "clutch", "cable", "headlight", "seat", "plug", "spark", "chain",
    "tank", "pads", "bulb", "side", "hello", "price", "stock",
])
def test_ordinary_words_never_corrected_by_query_processor(word):
    a = process_query(word, VOCAB, CONTEXT)
    assert a.typo_corrections == {}
    assert word in a.search_terms or word in {"hello", "price", "stock"}


def test_weather_today_never_becomes_washer():
    a = process_query("how is the weather today?", VOCAB, CONTEXT)
    assert "washer" not in a.search_terms and a.typo_corrections == {}


def test_sprocket_not_corrected_to_socket():
    assert process_query("chain sprocket", VOCAB, CONTEXT).typo_corrections == {}


def test_seat_not_corrected_to_seal():
    assert process_query("seat", VOCAB, CONTEXT).typo_corrections == {}


def test_known_words_and_short_words_untouched():
    assert closest_word("axle", sorted(VOCAB)) is None  # already known
    assert closest_word("nut", sorted(VOCAB)) is None  # too short
    assert closest_word("m12", sorted(VOCAB)) is None  # contains digits


def test_ambiguous_correction_refused():
    assert closest_word("seam", ["seal", "seat"]) is None  # two equally close


def test_first_letter_must_match():
    assert closest_word("measuring", sorted(VOCAB)) is None


def test_typo_corrections_recorded_separately_from_synonyms():
    a = process_query("front axel tire", VOCAB, CONTEXT)
    assert a.typo_corrections == {"axel": "axle"}
    assert a.corrections["tire"] == "tyre" and "tire" not in a.typo_corrections


# --- part-number near misses (suggest only) ----------------------------------------
def test_incomplete_part_number_suggests_unique_match():
    assert near_part_numbers("DJ15104", PART_NUMBERS) == ["DJ151041"]
    assert near_part_numbers("LAC0197", PART_NUMBERS) == ["LAC00197"]


def test_exact_or_distant_numbers_do_not_suggest():
    assert near_part_numbers("DJ151041", PART_NUMBERS) == []
    assert near_part_numbers("ZZ999999", PART_NUMBERS) == []
    assert near_part_numbers("151", PART_NUMBERS) == []


def test_non_unique_near_miss_refused():
    assert near_part_numbers("AB12345", ["AB12346", "AB12347"]) == []


# --- modifier conflicts ------------------------------------------------------------------
@pytest.mark.parametrize("query, record, expected_pair", [
    ("rear axle", "AXLE - FRONT", ("rear", "front")),
    ("rear wheel", "WHEEL FRONT 1.85X17", ("rear", "front")),
    ("rear tyre", "TYRE 80/100-17 Front Wheel Assembly - Disc Brake", ("rear", "front")),
    ("back wheel", "WHEEL FRONT", ("back", "front")),
    ("external circlip", "CIRCLIP INTERNAL", ("external", "internal")),
    ("left mirror", "MIRROR RIGHT", ("left", "right")),
    ("lower arm", "ARM UPPER", ("lower", "upper")),
    ("outer ring", "RING INNER", ("outer", "inner")),
])
def test_contradicting_modifiers_conflict(query, record, expected_pair):
    assert expected_pair in modifier_conflicts(query, record)


@pytest.mark.parametrize("query, record", [
    ("front axle", "AXLE - FRONT"),
    ("front tyre", "TYRE 80/100-17 Front Wheel Assembly - Disc Brake"),
    ("internal circlip", "CIRCLIP INTERNAL"),
    ("axle", "AXLE - FRONT"),  # no modifier in the question: nothing to contradict
    ("rear axle", "AXLE"),  # record states no direction: not a contradiction
    ("left mirror", "MIRROR LEFT RIGHT"),  # record mentions both sides
])
def test_compatible_or_absent_modifiers_do_not_conflict(query, record):
    assert modifier_conflicts(query, record) == []


def test_analysis_records_modifiers():
    assert process_query("rear axle", VOCAB, CONTEXT).modifiers == ("rear",)
    assert process_query("front axle", VOCAB, CONTEXT).modifiers == ("front",)
    assert process_query("axle", VOCAB, CONTEXT).modifiers == ()


# --- approved synonym dictionary is applied, and only the approved terms ---------------------
@pytest.mark.parametrize("term, mapped", [
    ("screw", "bolt"), ("rim", "wheel"), ("spindle", "axle"), ("collar", "spacer"),
    ("rotor", "disc"), ("speedo", "speedometer"), ("snap ring", "circlip"),
    ("speed pickup", "sensor speed"), ("tire", "tyre"),
])
def test_approved_terms_are_mapped(term, mapped):
    assert process_query(term, VOCAB, CONTEXT).corrections[term] == mapped


@pytest.mark.parametrize("word", ["snap", "pickup", "odometer", "retaining", "grease", "lock", "air"])
def test_words_outside_approved_phrases_are_not_mapped(word):
    assert process_query(word, VOCAB, CONTEXT).corrections == {}


def test_longest_phrase_wins_over_its_parts():
    brake_rotor = process_query("brake rotor", VOCAB, CONTEXT).synonym_matches
    assert [(m.phrase, m.relation) for m in brake_rotor] == [("brake rotor", "equivalent")]
    rotor = process_query("rotor", VOCAB, CONTEXT).synonym_matches
    assert [(m.phrase, m.relation) for m in rotor] == [("rotor", "related")]
    internal = process_query("internal snap ring", VOCAB, CONTEXT).synonym_matches
    assert [(m.phrase, m.relation) for m in internal] == [("internal snap ring", "equivalent")]
    tubeless = process_query("tubeless tire valve", VOCAB, CONTEXT).synonym_matches
    assert [(m.phrase, m.relation) for m in tubeless] == [("tubeless tire valve", "equivalent")]
    generic = process_query("tire valve", VOCAB, CONTEXT).synonym_matches
    assert [(m.phrase, m.relation) for m in generic] == [("tire valve", "related")]


def test_dictionary_can_be_switched_off_for_a_call():
    from app.synonyms import SynonymTable

    a = process_query("screw", VOCAB, CONTEXT, synonyms=SynonymTable())
    assert a.synonym_matches == () and a.corrections == {}


def test_old_built_in_confident_map_is_gone():
    import app.query_processor as qp

    assert not hasattr(qp, "SYNONYMS")  # rotor / speedo are related-only now


def test_only_the_synonym_module_references_the_synonym_file():
    """Looks at real string constants (docstrings and comments contain spaces and are ignored)."""
    import ast
    from pathlib import Path

    offenders = []
    for path in Path(__file__).resolve().parent.parent.joinpath("app").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if value.lower().endswith("synonyms.json") and " " not in value.strip() and "\n" not in value:
                    offenders.append((path.name, value))
    assert {name for name, _ in offenders} <= {"synonyms.py"}
