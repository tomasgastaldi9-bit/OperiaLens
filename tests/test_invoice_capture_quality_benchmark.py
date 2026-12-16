from operia.invoice_capture_quality_benchmark import calibrate, recapture_metrics, should_recapture


def capture(confidence, *, exact=False, confirmed=False, status="ok"):
    return dict(confidence=confidence, raw_exact=exact, confirmed=confirmed, status=status)


def test_signal_does_not_ask_on_confirmed_numbers_or_process_failures():
    assert should_recapture(capture(.1), .25)
    assert not should_recapture(capture(.25), .25)
    assert not should_recapture(capture(.1, confirmed=True), .25)
    assert not should_recapture(capture(.1, status="allocation_failure"), .25)


def test_calibration_limits_requests_on_readable_captures():
    rows = [capture(.5, exact=True)] * 10 + [capture(.2), capture(.4), capture(.8)]
    result = calibrate(rows)
    assert result["threshold"] == .45
    assert result["metrics"]["useful"] == 2
    assert result["metrics"]["unnecessary"] == 0
    assert recapture_metrics(rows, 1.01)["unnecessary"] == 10
