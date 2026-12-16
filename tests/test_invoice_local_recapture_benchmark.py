from operia.invoice_local_recapture_benchmark import crop_region, local_confidence, local_recapture


def word(text, left, right, confidence=96):
    box = [left, 10, right, 21]
    return dict(text=text, box=box, image_box=box, confidence=confidence)


def test_local_confidence_uses_number_on_invoice_row():
    label = [word("Invoice", 10, 40), word("number", 44, 76)]
    identifier = word("INV-001", 200, 250, 93)
    assert local_confidence([*label, identifier]) == 93
    assert local_confidence([*label, word("2026-01-02", 200, 260)]) == 0
    assert local_confidence([identifier]) is None
    assert local_confidence([*label, identifier, word("PO-123", 300, 330)]) is None


def test_strong_local_evidence_suppresses_alert_and_unread_local_can_trigger():
    row = dict(confirmed=False, status="ok", confidence=.4, local_confidence=95)
    assert not local_recapture(row, .85, 80)
    assert local_recapture(dict(row, confidence=.95, local_confidence=25), .85, 80)
    assert local_recapture(dict(row, local_confidence=None), .85, 80)
    assert not local_recapture(dict(row, confirmed=True, local_confidence=25), .85, 80)
    assert not local_recapture(dict(row, status="wall_limit"), .85, 80)


def test_crop_region_drops_absent_reference_and_clips_visible_reference():
    assert crop_region((20, 20, 40, 40), (0, 50, 100, 100)) is None
    assert crop_region((40, 20, 70, 40), (50, 0, 100, 100)) == [0, 102, 304, 204]
