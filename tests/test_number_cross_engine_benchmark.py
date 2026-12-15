from operia.number_cross_engine_benchmark import apply_confirmation


def test_cross_engine_conflict_preserves_prior_answer():
    baseline = dict(present=True, correct=True, grounded=True, po_confusion=False)
    row = dict(agreement=baseline, header=baseline, header_added=False, status="page_agreement")
    assert apply_confirmation(row, None, None) == row

    empty = dict(present=False, correct=False, grounded=False, po_confusion=False)
    row = dict(agreement=empty, header=empty, header_added=False, status="unconfirmed_header_read")
    crop = dict(candidate="INV-008", correct=True, grounded=True, po_confusion=False)
    assert apply_confirmation(row, crop, "INV-009") == row
    assert apply_confirmation(row, crop, "PO-008") == row
    result = apply_confirmation(row, crop, " INV-008\n")
    assert result["header"] == baseline and result["header_added"]


def test_cross_engine_agreement_can_still_be_wrong():
    empty = dict(present=False, correct=False, grounded=False, po_confusion=False)
    row = dict(agreement=empty, header=empty, header_added=False, status="unconfirmed_header_read")
    crop = dict(candidate="INV-008", correct=False, grounded=False, po_confusion=False)
    result = apply_confirmation(row, crop, "INV-008")
    assert result["header_added"] and not result["header"]["grounded"]
