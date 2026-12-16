from operia.invoice_recapture_recheck import counts, meets_criterion, previous_outcome


def test_paired_result_counts_alert_saved_by_new_confirmation():
    row = dict(raw_exact=True, status="ok", ocr_status="ok", confidence=.5,
               local_confidence=None, confirmed=True, grounded=True, added_candidate=True,
               po_confusion=False, wall_ms=200)
    report = counts([row], {"general": .8, "local": 90})
    assert report["local_previous"]["unnecessary"] == 1
    assert report["local_aligned_fixed"]["unnecessary"] == 0
    assert report["new_grounded"] == 1
    assert report["old_grounded"] == 0


def test_legacy_outcome_survives_failure_of_new_confirmation():
    row = {"added_candidate": True, "confirmed": False, "grounded": False,
           "status": "confirmation_wall_limit", "ocr_status": "ok"}
    assert previous_outcome(row)["status"] == "ok"


def test_recapture_criterion_requires_majority_and_preserves_confirmation_accuracy():
    metrics = {"readable": 10, "unreadable": 10, "unnecessary": 1, "useful": 6}
    assert meets_criterion(metrics, 0)
    assert not meets_criterion(metrics, 1)
    assert not meets_criterion(dict(metrics, useful=5), 0)
    assert not meets_criterion(dict(metrics, unnecessary=2), 0)
