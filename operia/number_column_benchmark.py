"""Evaluate row/column association on disjoint LedgerLens cohorts."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from operia.invoice_io import image_page
from operia.ledgerlens_number_cohort import REVISION, SHA256
from operia.ml_v4_number_external import PROFILES, load_capture
from operia.number_column_locator import locate_column_number
from operia.number_cross_engine_benchmark import manifest
from operia.number_header_benchmark import summarize
from operia.number_header_reread import locate_header_number, project_header_tokens
from operia.number_paddle_locator_benchmark import score
from operia.number_word_benchmark import MAX_DET_SIDE, prepare, read_headers
from operia.number_word_confirmation import compare_confirmation
from operia.pilot import overlap


def compare(task, *, grounded=overlap):
    directory, fixture, row, reading = task
    if reading is None:
        return row, row, None, False
    data, region = load_capture(directory, fixture, row["profile"])
    raster = image_page(data)
    started = perf_counter()
    tokens = project_header_tokens(reading["tokens"], raster)
    legacy = locate_header_number(raster, read_header=lambda _: tokens)
    line, word = compare_confirmation(raster, legacy)
    baseline = line or word
    baseline_ms = (perf_counter() - started) * 1000
    candidate = None
    added = None
    word_only = False
    if baseline is None:
        candidate = locate_column_number(tokens)
        if candidate != legacy:
            full_line, added = compare_confirmation(raster, candidate)
            word_only = bool(added and not full_line)

    def record(result, location, elapsed):
        return dict(row, header=score(result, fixture, region, grounded=grounded) if result else row["agreement"],
                    status="confirmed" if result else "unconfirmed_header_read" if location else "no_header_candidate",
                    header_added=result is not None, header_ms=reading["latency_ms"] + elapsed)

    return (record(baseline, legacy, baseline_ms),
            record(baseline or added, legacy or candidate, (perf_counter() - started) * 1000),
            score(candidate, fixture, region, grounded=grounded), word_only)


def metrics(paired):
    old = [baseline for baseline, *_ in paired]
    new = [trial for _, trial, *_ in paired]
    located = [candidate for _, _, candidate, _ in paired if candidate is not None]
    added = [trial["header"] for baseline, trial, *_ in paired
             if not baseline["header_added"] and trial["header_added"]]
    return dict(
        legacy=summarize(old), trial=summarize(new),
        column_locations={key: sum(row[key] for row in located)
                          for key in ("present", "correct", "grounded", "po_confusion")},
        new_grounded=sum(row["grounded"] for row in added),
        new_errors=sum(not row["grounded"] for row in added),
        new_po_confusions=sum(row["po_confusion"] for row in added),
        new_word_only=sum(word_only for *_, word_only in paired),
        lost_grounded=sum(base["header"]["grounded"] and not trial["header"]["grounded"]
                          for base, trial, *_ in paired),
    )


def run(directory, exclude, cached, jobs):
    cohorts = [manifest(path) for path in (directory, *exclude)]
    for cohort in cohorts:
        if cohort["checksum"] != SHA256 or cohort["revision"] != REVISION or len(cohort["documents"]) != 40:
            raise ValueError("Unexpected LedgerLens cohort")
    fixtures = {row["id"]: row for row in cohorts[0]["documents"]}
    documents = [row for cohort in cohorts for row in cohort["documents"]]
    for key in ("id", "sha256"):
        if len({row[key] for row in documents}) != len(documents):
            raise ValueError(f"Overlapping LedgerLens cohorts by {key}")
    with TemporaryDirectory() as folder, ProcessPoolExecutor(max_workers=jobs) as pool:
        crops = Path(folder)
        tasks = [(directory, fixture, profile, crops)
                 for fixture in fixtures.values() for profile in PROFILES]
        prepared = list(pool.map(prepare, tasks))
        pending = [job for _, job in prepared if job]
        elapsed = None
        if cached:
            outputs = [json.loads(path.read_text()) for path in cached]
            readings = {row["id"]: row for output in outputs for row in output.pop("rows")}
            # Previously archived diagnostic output covers every page in its cohort.
            if readings.keys() != {f"{doc}-{profile}" for doc in fixtures for profile in PROFILES}:
                raise ValueError("Cached OCR does not match the diagnostic captures")
        elif pending:
            start = perf_counter()
            readings, outputs = read_headers(crops, pending)
            elapsed = (perf_counter() - start) * 1000
            if readings.keys() != {job["id"] for job in pending}:
                raise ValueError("Unexpected Paddle response")
        else:
            readings, outputs = {}, []
        paired = list(pool.map(compare, [
            (directory, fixtures[row["id"]], row, readings[job["id"]] if job else None)
            for row, job in prepared
        ]))
    profiles = {}
    for profile in PROFILES:
        group = [result for result in paired if result[0]["profile"] == profile]
        profiles[profile] = dict(
            metrics(group),
            with_po=metrics([result for result in group if result[0]["has_po"]]),
            without_po=metrics([result for result in group if not result[0]["has_po"]]),
        )
    po_gaps = [
        max(0, row["region"][1]-row["purchase_order_box"][3], row["purchase_order_box"][1]-row["region"][3])
        for row in fixtures.values() if row["purchase_order_box"] is not None
    ]
    return dict(
        revision=REVISION, source_sha256=SHA256, ids=list(fixtures), profiles=profiles,
        po_box_vertical_gap_px_median=median(po_gaps) if po_gaps else None,
        paddle_runtime=dict(workers=outputs, batch_wall_ms=elapsed, max_det_side=MAX_DET_SIDE, cached=bool(cached)),
        meets_quality_criterion=profiles["degraded"]["new_grounded"] >= 8 and all(
            not (p["new_errors"] or p["lost_grounded"] or p["trial"]["changed_existing"])
            for p in profiles.values()
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--exclude", nargs="+", default=[], type=Path)
    source.add_argument("--diagnostic-cache", nargs=2, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    report = run(args.directory, args.exclude, args.diagnostic_cache, args.jobs)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
