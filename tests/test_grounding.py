"""Grounding validator tests (pure, using hand-built records)."""
from app.grounding import validate_answer
from app.query_processor import COMPATIBILITY, PAGE, QUANTITY
from app.retrieval import RetrievedPart


def rec(pn="DJ151041", desc="AXLE - FRONT", qty=1, page=49, diagram=4, serial=4) -> RetrievedPart:
    return RetrievedPart(
        assembly_part_id=serial, model_name="Pulsar N-125", model_code="00JZF7ZZ",
        assembly_name="Front Wheel Assembly - Disc Brake", assembly_number=28,
        part_number=pn, part_number_search=pn.upper(), description=desc, quantity=qty,
        diagram_reference=diagram, source_pdf_page=page, serial_number=serial,
    )


def test_good_answer_passes():
    text = "The front axle is DJ151041 (AXLE - FRONT). Quantity 1, diagram reference 4, page 49."
    assert validate_answer(text, [rec()], frozenset({QUANTITY, PAGE})) == []


def test_invented_part_number_rejected():
    text = "The front axle is DJ151041 and the spacer is ZZ999999."
    problems = validate_answer(text, [rec()])
    assert any("ZZ999999" in p for p in problems)


def test_wrong_quantity_rejected():
    text = "DJ151041 AXLE - FRONT: the required quantity is 7."
    problems = validate_answer(text, [rec()], frozenset({QUANTITY}))
    assert any("7" in p for p in problems)


def test_wrong_page_rejected():
    text = "DJ151041 is on page 12."
    assert validate_answer(text, [rec()], frozenset({PAGE}))


def test_altered_case_part_number_rejected():
    r = rec(pn="Dh201079", desc="SENSOR SPEED-ASSY", page=50, diagram=16, serial=16)
    assert validate_answer("The speed sensor is DH201079.", [r])  # case changed
    assert validate_answer("The speed sensor is Dh201079.", [r]) == []


def test_missing_record_rejected():
    records = [rec(), rec("DE151008", "SEAL - OIL", serial=5, diagram=5)]
    assert validate_answer("The axle is DJ151041.", records)


def test_compatibility_claim_rejected():
    text = "Yes, DJ151041 is compatible with the Pulsar 150."
    assert validate_answer(text, [rec()], frozenset({COMPATIBILITY}))
    ok = "DJ151041 is AXLE - FRONT. The data has no compatibility information."
    assert validate_answer(ok, [rec()], frozenset({COMPATIBILITY})) == []


def test_no_records_must_not_contain_part_numbers():
    assert validate_answer("Try part DJ151041.", [])
    assert validate_answer("I could not find that part.", []) == []


def test_empty_answer_rejected():
    assert validate_answer("   ", [rec()])
