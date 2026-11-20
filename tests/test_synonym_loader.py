"""Synonym loader and matcher (pure; temporary files only, the real file is never modified)."""
import json

import pytest

from app.synonyms import SynonymFileError, SynonymTable, get_default_table, load_synonyms


def write(tmp_path, doc):
    path = tmp_path / "syn.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def entry(id_, terms, maps_to):
    return {"id": id_, "terms": terms, "maps_to": maps_to, "catalogue_targets": [], "note": "n"}


BASE = {"equivalent": [entry("E1", ["brake rotor"], ["disc", "brake"])],
        "related": [entry("R1", ["rotor"], ["disc"])], "do_not_map": [{"term": "odometer", "reason": "r"}]}


def test_loads_and_matches_longest_phrase_first(tmp_path):
    table = load_synonyms(write(tmp_path, BASE))
    pieces = table.segments(["my", "brake", "rotor", "is", "worn", "rotor"])
    assert [(text, e.id if e else None) for text, e in pieces] == [
        ("my", None), ("brake rotor", "E1"), ("is", None), ("worn", None), ("rotor", "R1")]


def test_empty_table_matches_nothing():
    assert not SynonymTable() and SynonymTable().segments(["a", "rotor"]) == [("a", None), ("rotor", None)]


def test_same_term_in_equivalent_and_related_is_rejected(tmp_path):
    doc = {**BASE, "related": [entry("R1", ["brake rotor"], ["disc"])]}
    with pytest.raises(SynonymFileError, match="appears in both"):
        load_synonyms(write(tmp_path, doc))


def test_excluded_term_cannot_be_mapped(tmp_path):
    doc = {**BASE, "related": [entry("R1", ["odometer"], ["speedometer"])]}
    with pytest.raises(SynonymFileError, match="excluded"):
        load_synonyms(write(tmp_path, doc))


def test_slash_separated_exclusions_are_each_excluded(tmp_path):
    doc = {**BASE, "do_not_map": [{"term": "bush / bushing / sleeve", "reason": "r"}],
           "related": [entry("R1", ["sleeve"], ["spacer"])]}
    with pytest.raises(SynonymFileError):
        load_synonyms(write(tmp_path, doc))


def test_missing_or_invalid_file_is_an_error_not_silence(tmp_path):
    with pytest.raises(SynonymFileError, match="not found"):
        load_synonyms(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json", encoding="utf-8")
    with pytest.raises(SynonymFileError, match="not valid JSON"):
        load_synonyms(bad)


def test_hyphen_and_space_forms_are_the_same_term(tmp_path):
    doc = {"equivalent": [entry("E1", ["snap-ring", "snap ring"], ["circlip"])], "related": [], "do_not_map": []}
    table = load_synonyms(write(tmp_path, doc))
    assert len(table.entries[0].terms) == 1  # duplicates collapse after normalisation


def test_default_table_follows_the_config_switch(monkeypatch):
    from app import config

    monkeypatch.setattr(config, "SYNONYMS_ENABLED", False)
    assert not get_default_table()
    monkeypatch.setattr(config, "SYNONYMS_ENABLED", True)
    assert get_default_table()
