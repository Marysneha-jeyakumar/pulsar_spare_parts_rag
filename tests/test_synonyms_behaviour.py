"""Behaviour of every approved synonym (data/synonyms.json, revision 3), dictionary ENABLED.

Part 1: exclusions, conflicts and unrelated questions must hold with the dictionary on.
Part 2: equivalent terms retrieve normally; related terms only ever give labelled
suggestions. These tests were written before activation and are run unweakened.
"""
import pytest

from app import config
from app.query_processor import process_query
from app.retrieval import OUTCOME_AMBIGUOUS, OUTCOME_CONFIDENT, OUTCOME_NONE, OUTCOME_SUGGESTION

ENABLED = getattr(config, "SYNONYMS_ENABLED", False)
needs_activation = pytest.mark.skipif(not ENABLED, reason="dictionary not enabled (awaiting owner confirmation)")


@pytest.fixture()
def search(retriever, profile):
    def run(question: str):
        return retriever.search(process_query(question, *profile))

    return run


def numbers(result) -> set[str]:
    return {p.part_number for p in result.results}


# =============================== PART 1: true without the dictionary ==============================
def test_dictionary_is_enabled():
    assert ENABLED is True


def test_generic_circlip_matches_natively_not_through_a_synonym(search):
    r = search("circlip")
    assert numbers(r) == {"KEBB3515"} and r.outcome == OUTCOME_CONFIDENT
    assert search("internal circlip").outcome == OUTCOME_CONFIDENT  # words are in the description


@pytest.mark.parametrize("query", ["odometer drive plate", "abs sensor", "inner tube valve", "alloy wheel",
                                   "drive shaft"])
def test_excluded_terms_are_never_confident(search, query):
    r = search(query)
    assert r.outcome != OUTCOME_CONFIDENT, query
    assert "DJ151041" not in numbers(r)  # a shaft is never presented as the axle


def test_odometer_is_not_mapped_to_the_speedometer_plate(search):
    r = search("odometer drive plate")
    assert any("odometer" in x for x in r.reasons)  # reported as an unmatched word, not a synonym


@pytest.mark.parametrize("query", ["bush", "bushing", "sleeve", "rubber", "abs"])
def test_excluded_single_words_find_nothing(search, query):
    assert search(query).results == [], query


@pytest.mark.parametrize("query", ["rear axle", "rear brake disc", "external circlip", "rear tyre"])
def test_front_rear_and_internal_external_conflicts_still_hold(search, query):
    r = search(query)
    assert r.results == [] and r.conflicts, query


@pytest.mark.parametrize("query", ["engine piston", "what is the capital of France?", "how is the weather today?",
                                   "chain sprocket", "tell me a joke", "headlight bulb"])
def test_unrelated_questions_find_nothing(search, query):
    assert search(query).results == [], query


def test_left_right_handling_is_independent_of_the_dictionary(search):
    r = search("I need the left axle.")
    assert r.outcome == OUTCOME_SUGGESTION and r.unsupported_qualifiers


# =============================== PART 2: specification for activation =============================
EQUIVALENT_CONFIDENT = [
    ("disk brake", {"JZ131949"}),
    ("brake rotor", {"JZ131949"}),
    ("brake disk", {"JZ131949"}),
    ("internal snap ring", {"KEBB3515"}),
    ("internal circlip", {"KEBB3515"}),
    ("flat washer", {"KDAA1222"}),
    ("tubeless tyre valve", {"DK151026"}),
    ("tubeless tire valve", {"DK151026"}),
]


@needs_activation
@pytest.mark.parametrize("query, expected", EQUIVALENT_CONFIDENT)
def test_equivalent_terms_support_normal_retrieval(search, query, expected):
    r = search(query)
    assert numbers(r) == expected and r.outcome == OUTCOME_CONFIDENT, query


@needs_activation
def test_tire_and_tires_mean_tyre(search):
    for query in ("tire", "tires"):
        r = search(query)
        assert numbers(r) == {"JF131010", "DK151026"} and r.outcome == OUTCOME_AMBIGUOUS


RELATED_SUGGESTION = [
    ("rotor", {"JZ131949"}),
    ("snap ring", {"KEBB3515"}),
    ("retaining ring", {"KEBB3515"}),
    ("rim", {"56DH2Z9L"}),
    ("wheel rim", {"56DH2Z9L"}),
    ("spindle", {"DJ151041"}),
    ("front spindle", {"DJ151041"}),
    ("speed pickup", {"Dh201079"}),
    ("lock nut", {"59150003"}),
    ("screw", {"LAC00197"}),
    ("air valve", {"DK151026"}),
    ("grease seal", {"DE151008", "30151033"}),
    ("collar", {"DS151058", "DE151006"}),
    ("distance piece", {"DS151058", "DE151006"}),
    ("speedo", {"DE151012"}),
    ("tyre valve", {"DK151026"}),   # owner decision: generic tyre valve is related-only
    ("tire valve", {"DK151026"}),
]


@needs_activation
@pytest.mark.parametrize("query, expected", RELATED_SUGGESTION)
def test_related_terms_only_ever_produce_labelled_suggestions(search, query, expected):
    r = search(query)
    assert numbers(r) == expected, query
    assert r.outcome == OUTCOME_SUGGESTION, query  # never confident, never an equivalent replacement
    assert any("related" in x for x in r.reasons), query


@needs_activation
def test_speedo_is_not_mapped_to_the_speed_sensor(search):
    assert "Dh201079" not in numbers(search("speedo"))


@needs_activation
def test_brake_rotor_versus_rotor(search):
    assert search("brake rotor").outcome == OUTCOME_CONFIDENT
    assert search("rotor").outcome == OUTCOME_SUGGESTION


@needs_activation
def test_generic_versus_specific_circlips(search):
    assert search("internal snap ring").outcome == OUTCOME_CONFIDENT
    assert search("snap ring").outcome == OUTCOME_SUGGESTION
    assert search("retaining ring").outcome == OUTCOME_SUGGESTION
    assert search("external snap ring").results == []  # conflicts with CIRCLIP INTERNAL
    assert search("external retaining ring").results == []


@needs_activation
def test_tubeless_versus_generic_tyre_valve(search):
    assert search("tubeless tyre valve").outcome == OUTCOME_CONFIDENT
    assert search("tubeless tire valve").outcome == OUTCOME_CONFIDENT
    # The description contains the words TYRE and VALVE, but a generic valve must not be confident.
    for query in ("tyre valve", "tire valve", "air valve", "do you have a tyre valve?"):
        r = search(query)
        assert numbers(r) == {"DK151026"} and r.outcome == OUTCOME_SUGGESTION, query


@needs_activation
def test_speedo_stays_related_to_the_plate_only(search):
    r = search("speedo")
    assert numbers(r) == {"DE151012"} and r.outcome == OUTCOME_SUGGESTION
    assert "Dh201079" not in numbers(r)  # never mapped to SENSOR SPEED-ASSY
    assert search("speedo sensor").outcome == OUTCOME_SUGGESTION  # never a confident match


@needs_activation
def test_equivalent_match_is_reported_not_hidden(search):
    assert any("flat washer" in n for n in search("flat washer").notes)


@needs_activation
@pytest.mark.parametrize("query", ["odometer", "odometer drive plate", "abs sensor", "inner tube valve",
                                   "alloy wheel", "drive shaft", "bushing", "sleeve", "rubber"])
def test_excluded_terms_stay_unmapped_after_activation(search, query):
    r = search(query)
    assert r.outcome != OUTCOME_CONFIDENT
    assert not any("related" in x or "synonym" in x for x in r.reasons)


@needs_activation
def test_synonyms_do_not_bypass_modifier_or_qualifier_protection(search):
    assert search("rear brake rotor").results == [] and search("rear spindle").results == []
    for query in ("left spindle", "left brake rotor"):
        r = search(query)
        assert r.outcome == OUTCOME_SUGGESTION and r.unsupported_qualifiers, query


@needs_activation
def test_displayed_values_still_come_from_the_database(search):
    r = search("lock nut")
    part = r.results[0]
    assert (part.part_number, part.description, part.quantity, part.source_pdf_page) == (
        "59150003", "NUT U - M12", 1, 50)  # catalogue text, never the customer's wording
    assert search("speed pickup").results[0].part_number == "Dh201079"  # original case kept
