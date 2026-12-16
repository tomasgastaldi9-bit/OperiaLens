"""Pair recapture decisions with and without aligned-row confirmation."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from operia.external_header_benchmark import REVISION as FATURA_REVISION, TRAIN_SHA256, inside_region
from operia.invoice_capture_quality_benchmark import MAX_FALSE_RATE, recapture_metrics
from operia.invoice_local_recapture_benchmark import (
    BASE_THRESHOLD, calibrate, check_reserved, evaluate, local_metrics,
)
from operia.ledgerlens_number_cohort import REVISION as LEDGER_REVISION, SHA256
from operia.number_column_locator import locate_aligned_column_number
from operia.number_light_ocr_benchmark import check_manifest
from operia.number_worker_benchmark import summarize_runtime
from operia.pilot import overlap

PREVIOUS_RULE = {"general": 1.0, "local": 100}


def previous_outcome(row):
    # The new locator runs only when the previous locators produce no candidate.
    if not row["added_candidate"]:
        return row
    return dict(row, confirmed=False, grounded=False, status=row["ocr_status"])


def counts(rows, rule):
    previous = [previous_outcome(row) for row in rows]
    return dict(
        global_previous=recapture_metrics(previous, BASE_THRESHOLD),
        local_previous=local_metrics(previous, **PREVIOUS_RULE),
        local_aligned_fixed=local_metrics(rows, **PREVIOUS_RULE),
        local_aligned_recalibrated=local_metrics(rows, rule["general"], rule["local"]),
        old_grounded=sum(row["grounded"] for row in previous),
        new_grounded=sum(row["added_candidate"] and row["grounded"] for row in rows),
        old_errors=sum(row["confirmed"] and not row["grounded"] for row in previous),
        new_errors=sum(row["added_candidate"] and row["confirmed"] and not row["grounded"] for row in rows),
        new_po_confusions=sum(row["added_candidate"] and row["po_confusion"] for row in rows),
        new_candidates=sum(row["added_candidate"] for row in rows),
        runtime=summarize_runtime(rows),
    )


def meets_criterion(metrics, new_errors):
    return bool(
        metrics["readable"] and metrics["unreadable"] and not new_errors
        and metrics["unnecessary"] <= MAX_FALSE_RATE * metrics["readable"]
        and metrics["useful"] > .5 * metrics["unreadable"]
    )


def check_fatura(directory, previous):
    current = check_manifest(directory)
    older = [row for path in previous for row in check_manifest(path)]
    for key in ("id", "sha256"):
        if {row[key] for row in current} & {row[key] for row in older}:
            raise ValueError(f"Reserved FATURA2 cohort repeats {key}")
    return current


def run(development, reserved, previous_ledger, previous_fatura, jobs):
    dev = check_reserved(development, previous_ledger)
    test = check_fatura(reserved, previous_fatura)
    if {row["sha256"] for row in dev} & {row["sha256"] for row in test}:
        raise ValueError("Repeated images across generators")
    worker = partial(evaluate, fallback=locate_aligned_column_number)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        training = list(pool.map(worker, [(development, row, overlap) for row in dev]))
        training_rows = [row for record in training for row in record.values()]
        rule = calibrate(training_rows)
        print(json.dumps(rule), flush=True)
        records = list(pool.map(worker, [(reserved, row, inside_region) for row in test]))
    totals = counts([row for record in records for row in record.values()], rule)
    return dict(
        development_source=dict(revision=LEDGER_REVISION, checksum=SHA256, ids=[row["id"] for row in dev]),
        reserved_source=dict(revision=FATURA_REVISION, checksum=TRAIN_SHA256, documents=[
            {key: row[key] for key in ("id", "layout", "sha256")} for row in test
        ]),
        fixed_rule=PREVIOUS_RULE, recalibrated_rule=rule, development=counts(training_rows, rule),
        reserved=totals,
        profiles={profile: counts([record[profile] for record in records], rule) for profile in records[0]},
        meets_criterion={name: meets_criterion(totals[name], totals["new_errors"])
                         for name in ("local_aligned_fixed", "local_aligned_recalibrated")},
        passes_stage=totals["runtime"]["statuses"] == {"ok": totals["runtime"]["attempts"]},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--reserved", required=True, type=Path)
    parser.add_argument("--previous-ledger", required=True, type=Path, nargs=2)
    parser.add_argument("--previous-fatura", required=True, type=Path, nargs=3)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    report = run(args.development, args.reserved, args.previous_ledger, args.previous_fatura, args.jobs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
