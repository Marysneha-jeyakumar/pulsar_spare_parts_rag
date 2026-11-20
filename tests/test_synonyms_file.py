"""Structure and approval checks for data/synonyms.json. Does NOT activate the dictionary."""
import json
import re
from pathlib import Path

import pytest

from app.config import DATA_FILE, PROJECT_ROOT
from app.query_processor import MODIFIER_GROUPS

SYN_FILE = PROJECT_ROOT / "data" / "synonyms.json"
EXPECTED_ENTRY_KEYS = {"id", "terms", "maps_to", "catalogue_targets", "note"}

# What the owner approved (revision 3). Any other entry or term is an unapproved invention.
APPROVED_EQUIVALENT_TERMS = {
    "tire", "tires", "disk", "brake rotor", "brake disk", "internal circlip",
    "internal snap ring", "internal snap-ring", "flat washer",
    "tubeless tyre valve", "tubeless tire valve",
}
APPROVED_RELATED_TERMS = {
    "rotor", "snap ring", "snap-ring", "retaining ring", "rim", "wheel rim", "spindle",
    "front spindle", "speed pickup", "lock nut", "screw", "air valve", "grease seal",
    "collar", "distance piece", "speedo", "tyre valve", "tire valve",
}
APPROVED_EXCLUSIONS = {"abs sensor", "inner tube valve", "alloy wheel", "shaft / drive shaft",
                       "bush / bushing / sleeve", "rubber", "odometer"}


@pytest.fixture(scope="module")
def doc():
    return json.loads(SYN_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def descriptions():
    return {i["description"] for i in json.loads(DATA_FILE.read_text("utf-8"))["items"]}


@pytest.fixture(scope="module")
def catalogue_words():
    data = json.loads(DATA_FILE.read_text("utf-8"))
    words = set()
    for item in data["items"]:
        words.update(re.findall(r"[a-z0-9]+", item["description"].lower()))
    words.update(re.findall(r"[a-z0-9]+", data["catalogue_section"]["name"].lower()))
    return words


def entries(doc, section):
    return doc[section]


def test_file_is_valid_json_with_expected_sections(doc):
    assert {"status", "revision", "purpose", "relations", "equivalent", "related",
            "modifier_conflicts", "missing_qualifier_protection", "do_not_map"} <= set(doc)
    assert doc["revision"] == 3
    assert set(doc["relations"]) == {"equivalent", "related"}


def test_status_says_enabled(doc):
    assert "APPROVED AND ENABLED" in doc["status"]


@pytest.mark.parametrize("section", ["equivalent", "related"])
def test_entry_structure(doc, section):
    assert entries(doc, section)
    for e in entries(doc, section):
        assert set(e) == EXPECTED_ENTRY_KEYS, e["id"]
        assert e["terms"] and e["maps_to"] and e["note"].strip()
        assert all(isinstance(t, str) and t == t.lower() and t.strip() == t for t in e["terms"] + e["maps_to"])
        assert all(isinstance(t, str) for t in e["catalogue_targets"])


def test_ids_unique_and_prefixed_by_relation(doc):
    ids = [e["id"] for s in ("equivalent", "related") for e in doc[s]]
    assert len(ids) == len(set(ids))
    assert all(e["id"].startswith("E") for e in doc["equivalent"])
    assert all(e["id"].startswith("R") for e in doc["related"])


def test_equivalent_and_related_are_kept_separate(doc):
    eq = {t for e in doc["equivalent"] for t in e["terms"]}
    rel = {t for e in doc["related"] for t in e["terms"]}
    assert eq.isdisjoint(rel)
    assert eq == APPROVED_EQUIVALENT_TERMS  # nothing invented, nothing dropped
    assert rel == APPROVED_RELATED_TERMS


def test_no_term_appears_twice(doc):
    seen = [t for s in ("equivalent", "related") for e in doc[s] for t in e["terms"]]
    assert len(seen) == len(set(seen))


def test_rotor_alone_related_but_brake_rotor_equivalent(doc):
    eq = {t for e in doc["equivalent"] for t in e["terms"]}
    rel = {t for e in doc["related"] for t in e["terms"]}
    assert "rotor" in rel and "rotor" not in eq
    assert {"brake rotor", "brake disk"} <= eq


def test_generic_snap_and_retaining_ring_related_internal_variants_equivalent(doc):
    eq = {t for e in doc["equivalent"] for t in e["terms"]}
    rel = {t for e in doc["related"] for t in e["terms"]}
    assert {"snap ring", "retaining ring"} <= rel and not ({"snap ring", "retaining ring"} & eq)
    assert {"internal circlip", "internal snap ring"} <= eq


def test_tubeless_valve_equivalent_generic_air_valve_related(doc):
    eq = {t for e in doc["equivalent"] for t in e["terms"]}
    rel = {t for e in doc["related"] for t in e["terms"]}
    assert {"tubeless tyre valve", "tubeless tire valve"} <= eq
    assert "air valve" in rel and "air valve" not in eq
    # Owner decision: a generic tyre valve is related-only (never equivalent).
    assert {"tyre valve", "tire valve"} <= rel and not ({"tyre valve", "tire valve"} & eq)


def test_speedo_related_only_and_not_mapped_to_the_sensor(doc):
    speedo = next(e for e in doc["related"] if "speedo" in e["terms"])
    assert "SENSOR SPEED-ASSY" not in speedo["catalogue_targets"]
    assert not any("speedo" in t for e in doc["equivalent"] for t in e["terms"])


def test_odometer_is_excluded_not_mapped(doc):
    mapped = {t for s in ("equivalent", "related") for e in doc[s] for t in e["terms"]}
    assert "odometer" not in mapped
    assert "odometer" in {d["term"] for d in doc["do_not_map"]}


def test_exclusions_preserved_and_never_mapped(doc):
    excluded = {d["term"] for d in doc["do_not_map"]}
    assert excluded == APPROVED_EXCLUSIONS
    assert all(d["reason"].strip() for d in doc["do_not_map"])
    mapped_terms = {t for s in ("equivalent", "related") for e in doc[s] for t in e["terms"]}
    for term in ("abs sensor", "inner tube valve", "alloy wheel", "rubber", "sleeve", "bush", "bushing",
                 "shaft", "drive shaft", "odometer"):
        assert term not in mapped_terms


def test_catalogue_targets_are_exact_verified_descriptions(doc, descriptions):
    for s in ("equivalent", "related"):
        for e in doc[s]:
            for target in e["catalogue_targets"]:
                assert target in descriptions, (e["id"], target)


def test_mapped_words_exist_in_the_catalogue(doc, catalogue_words):
    for s in ("equivalent", "related"):
        for e in doc[s]:
            for word in e["maps_to"]:
                assert word in catalogue_words, (e["id"], word)  # never maps to an invented word


def test_no_part_numbers_or_quantities_are_stored(doc):
    text = SYN_FILE.read_text(encoding="utf-8")
    items = json.loads(DATA_FILE.read_text("utf-8"))["items"]
    for item in items:
        assert item["part_number"] not in text and item["part_number_search"] not in text
    assert "quantity" not in {k for s in ("equivalent", "related") for e in doc[s] for k in e}


def test_modifier_groups_match_the_code_and_are_preserved(doc):
    in_file = [set(g) for g in doc["modifier_conflicts"]["groups"]]
    in_code = [set(left) | set(right) for left, right in MODIFIER_GROUPS]
    assert in_file == in_code
    # The full catalogue writes sides as LH / RH, so those abbreviations belong to the left/right group.
    assert {"left", "lh", "right", "rh"} in in_file and {"front", "rear", "back"} in in_file


def test_missing_qualifier_protection_is_documented(doc):
    text = doc["missing_qualifier_protection"]["purpose"].lower()
    assert "left" in text and "must not be recommended" in text


def test_speedo_never_targets_the_speed_sensor_in_any_entry(doc):
    for section in ("equivalent", "related"):
        for e in doc[section]:
            if "speedo" in e["terms"]:
                assert e["catalogue_targets"] == ["PLATE - DRIVE FOR SPEEDOMETER GEAR"]
                assert section == "related"


def test_the_real_file_passes_the_application_loader():
    from app.synonyms import load_synonyms

    table = load_synonyms(SYN_FILE)
    assert table and len(table.entries) == 7 + 13
