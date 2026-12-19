from pathlib import Path

from operia.number_pilot_benchmark import compare, regression_failures, run_workers
from operia.pilot import overlap

SAMPLES = Path(__file__).resolve().parents[1] / "web/public/samples"


def test_real_worker_demo_recovery_preservation_and_cutoff():
    specs = (
        ("number-recovery.png", [212, 96, 327, 122], False, "INV-09018"),
        ("number-cutoff.png", None, True, None),
        ("number-complete.png", [635, 98, 758, 120], False, "INV-09020"),
    )
    tasks = [((name, "original"), (SAMPLES / name).read_bytes(), box, clipped, expected)
             for name, box, clipped, expected in specs]
    baseline = run_workers(tasks, False)
    trial = run_workers(tasks, True)
    report = compare(tasks, baseline, trial, overlap)
    assert regression_failures({"original": report}, min_original_gains=1) == []
    old_recovery, old_cutoff, old_complete = (fields["invoice_number"] for _, fields in baseline)
    recovered, cutoff, complete = (fields["invoice_number"] for _, fields in trial)
    assert old_recovery["value"] is None
    assert recovered["value"] == "INV-09018" and recovered["state"] == "review_required"
    assert recovered["evidence_box"] is not None
    assert cutoff == old_cutoff and cutoff["value"] is None
    assert cutoff["abstention_reason"] == "invoice_number_check_right_edge"
    assert complete == old_complete and complete["value"] == "INV-09020"


def test_gate_rejects_wrong_recovery_existing_value_changes_and_latency_failure():
    runtime = {"statuses": {"ok": 40}, "timeout_count": 0}
    row = dict(documents=40, gains=8, wrong_new=0, on_clipped=0, changed_existing=0,
               changed_other_fields=0, baseline_runtime=runtime, trial_runtime=runtime)
    assert not regression_failures({"original": row})
    failures = regression_failures({"original": dict(
        row, gains=7, wrong_new=1, on_clipped=1, changed_existing=1,
        trial_runtime={"statuses": {"ok": 39, "504": 1}, "timeout_count": 1},
    )})
    assert len(failures) == 5
