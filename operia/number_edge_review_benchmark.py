"""Measure targeted invoice-number checks without discarding editable values."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from operia.external_header_benchmark import REVISION, TRAIN_SHA256
from operia.invoice_recapture_recheck import check_fatura
from operia.number_edge_benchmark import evaluate
from operia.number_edge_guard import near_truncated_edge
from operia.number_worker_benchmark import summarize_runtime

SETTINGS = Path(__file__).resolve().parents[1] / "web/lib/invoice-edge-review.json"


def review_counts(rows, margin):
    flagged = [(row, near_truncated_edge(row["edge"], margin, 0)) for row in rows]
    truncated = [marked for row, marked in flagged if row["prefix_error"] and row["reference_clipped"]]
    complete = [marked for row, marked in flagged if row["grounded"]]
    return dict(
        captures=len(rows), flagged=sum(marked for _, marked in flagged),
        truncated_prefixes=len(truncated), truncated_flagged=sum(truncated),
        truncated_without_warning=len(truncated)-sum(truncated),
        complete_values=len(complete), complete_flagged=sum(complete),
        errors_flagged=sum(marked and row["confirmed"] and not row["grounded"] for row, marked in flagged),
    )


def run(directory, previous, jobs):
    fixtures = check_fatura(directory, previous)
    margin = json.loads(SETTINGS.read_text())["rightMargin"]
    comparison = 10 if margin == 5 else 5
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(evaluate, [(directory, row) for row in fixtures]))
    rows = [row for result in results for row in result.values()]
    return dict(
        source=dict(revision=REVISION, checksum=TRAIN_SHA256, documents=[
            {key: row[key] for key in ("id", "layout", "sha256")} for row in fixtures
        ]),
        right_margin=margin, previous_margin=comparison,
        review=review_counts(rows, margin), previous=review_counts(rows, comparison),
        profiles={profile: review_counts([result[profile] for result in results], margin) for profile in results[0]},
        runtime=summarize_runtime(rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserved", required=True, type=Path)
    parser.add_argument("--previous", required=True, nargs=5, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", default=2, type=int)
    args = parser.parse_args()
    report = run(args.reserved, args.previous, args.jobs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
