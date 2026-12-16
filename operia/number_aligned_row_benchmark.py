"""Compare frozen invoice header association with a corroborated column fallback."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from operia.invoice_io import image_page
from operia.invoice_local_recapture_benchmark import check_reserved
from operia.ledgerlens_number_cohort import REVISION, SHA256
from operia.ml_v4_number_external import PROFILES, load_capture
from operia.number_column_locator import column_parts, locate_aligned_column_number
from operia.number_header_benchmark import evaluate as evaluate_page
from operia.number_header_reread import expanded_header
from operia.number_light_ocr_benchmark import recognize_capture
from operia.number_paddle_locator_benchmark import score
from operia.number_worker_benchmark import summarize_runtime
from operia.pilot import overlap
from operia.public_invoice_benchmark import located_rows


def evaluate(task, *, page_gate):
    directory, fixture, profile = task
    data, region = load_capture(directory, fixture, profile)
    if page_gate:
        page = evaluate_page((directory, fixture, profile, "ledgerlens"),
                             header_reader=lambda _: (None, "header_eligible"))
        eligible = page["status"] == "header_eligible"
        page_grounded = page["agreement"]["grounded"]
    else:
        eligible = True
        page_grounded = False
    with TemporaryDirectory() as directory:
        header = Path(directory) / "header.png"
        start = perf_counter()
        raster = image_page(data)
        expanded_header(raster).save(header)
        preparation_ms = (perf_counter() - start) * 1000
        reading = recognize_capture(raster, header, preparation_ms, "tesseract-6", None,
                                    eligible=True, fallback=locate_aligned_column_number)
    raw_exact = any(t["text"] == fixture["expected"] and overlap(t["box"], region) for t in reading["tokens"])
    parts = column_parts(located_rows(reading["tokens"]))
    digit_veto = bool(parts and score(parts[1], fixture, region)["grounded"]
                      and any(c.isdigit() for t in parts[2] for c in t["text"]))
    candidate = score(reading["candidate"], fixture, region)
    final = score(reading["confirmed"], fixture, region)
    added = reading["added_candidate"]
    return dict(
        profile=profile, layout=fixture["layout"], with_po=bool(fixture["purchaseOrder"]), eligible=eligible,
        page_grounded=page_grounded, raw_exact=raw_exact, digit_veto=digit_veto,
        legacy_grounded=not added and final["grounded"], new_candidate=added,
        new_candidate_grounded=added and candidate["grounded"],
        new_grounded=added and final["grounded"],
        new_error=added and final["present"] and not final["grounded"],
        new_po_confusion=added and final["po_confusion"], status=reading["status"], wall_ms=reading["wall_ms"],
    )


def counts(rows):
    metrics = ("raw_exact", "digit_veto", "page_grounded", "legacy_grounded", "new_candidate",
               "new_candidate_grounded", "new_grounded", "new_error", "new_po_confusion")
    return {"captures": len(rows), **{key: sum(row[key] for row in rows) for key in metrics}}


def summarize(rows):
    profiles = {}
    for profile in PROFILES:
        group = [row for row in rows if row["profile"] == profile]
        eligible = [row for row in group if row["eligible"]]
        profiles[profile] = dict(
            isolated=counts(group), eligible=counts(eligible), runtime=summarize_runtime(group),
            by_layout={design: counts([row for row in group if row["layout"] == design])
                       for design in ("a", "b")},
            with_po=counts([row for row in group if row["with_po"]]),
        )
    return profiles


def run(directory, previous, jobs, *, page_gate):
    fixtures = check_reserved(directory, previous)
    tasks = [(directory, row, profile) for row in fixtures for profile in PROFILES]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(partial(evaluate, page_gate=page_gate), tasks))
    profiles = summarize(rows)
    return dict(
        revision=REVISION, sha256=SHA256, page_gate=page_gate, profiles=profiles,
        documents=[{key: row[key] for key in ("id", "sha256", "layout")} for row in fixtures],
        passes_quality=(profiles["degraded"]["eligible"]["new_grounded"] >= 8 and all(
            not p["isolated"]["new_error"] for p in profiles.values()
        )),
        passes_stage=all(row["status"] == "ok" for row in rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--previous", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--page-gate", action="store_true")
    args = parser.parse_args()
    report = run(args.directory, args.previous, args.jobs, page_gate=args.page_gate)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
