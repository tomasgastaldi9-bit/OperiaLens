"""Validate an advisory recapture signal on an independent invoice generator."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image, ImageFilter

from operia.external_header_benchmark import REVISION as FATURA_REVISION, TRAIN_SHA256, inside_region
from operia.invoice_capture_quality_benchmark import (
    MAX_FALSE_RATE, THRESHOLDS, confidence_share, count_recapture, recapture_metrics, should_recapture,
)
from operia.invoice_io import canonical_box, image_page
from operia.ledgerlens_number_cohort import REVISION, SHA256
from operia.ml_v4_candidates import crop_value
from operia.ml_v4_number_external import load_capture
from operia.number_column_locator import DATE, LABEL, PO
from operia.number_cross_engine_benchmark import manifest
from operia.number_header_reread import expanded_header
from operia.number_light_ocr_benchmark import check_manifest, recognize_capture
from operia.number_worker_benchmark import summarize_runtime
from operia.pilot import overlap
from operia.public_invoice_benchmark import located_rows

BASE_THRESHOLD = .85
LOCAL_THRESHOLDS = (*range(0, 101, 10), 101)


def local_confidence(tokens):
    labels = [(line, spans, label) for line, spans in located_rows(tokens) for label in LABEL.finditer(line)]
    if len(labels) != 1:
        return None
    line, spans, label = labels[0]
    if PO.search(line) or any(start < label.end() < end for start, end, _ in spans):
        return None
    values = [
        token for start, _, token in spans
        if start >= label.end() and crop_value("invoice_number", token["text"])
        and not DATE.fullmatch(token["text"])
    ]
    return values[0]["confidence"] if len(values) == 1 else 0


def local_recapture(row, general, local):
    # A processing failure is not evidence of a poor capture.
    if row["status"] != "ok" or row["confirmed"]:
        return False
    evidence = row["local_confidence"]
    return row["confidence"] < general if evidence is None else evidence < local


def local_metrics(rows, general, local):
    return count_recapture((row, local_recapture(row, general, local)) for row in rows)


def calibrate(rows):
    feasible = []
    for general, local in product(THRESHOLDS, LOCAL_THRESHOLDS):
        counts = local_metrics(rows, general, local)
        if counts["unnecessary"] <= MAX_FALSE_RATE * counts["readable"]:
            feasible.append((general, local, counts))
    general, local, counts = max(feasible, key=lambda item: (
        item[2]["useful"], -item[2]["unnecessary"], -item[0], -item[1],
    ))
    return dict(general=general, local=local, metrics=counts)


def crop_region(box, bounds):
    left, top, right, bottom = bounds
    x0, y0, x1, y1 = box
    return canonical_box((x0-left, y0-top, x1-left, y1-top), right-left, bottom-top)


def variants(original, box):
    with Image.open(BytesIO(original)) as source:
        image = source.convert("RGB")
    width, height = image.size
    reference = canonical_box(box, width, height)
    yield "original", original, reference
    copies = [
        ("small-jpeg", image.resize((round(.55*width), round(.55*height)), Image.Resampling.LANCZOS), reference, 35),
        ("blur-light", image.filter(ImageFilter.GaussianBlur(.00125*width)), reference, 90),
        ("blur-heavy", image.filter(ImageFilter.GaussianBlur(.0025*width)), reference, 90),
    ]
    crops = {
        "crop-left": (round(.24*width), 0, width, height),
        "crop-right": (0, 0, round(.72*width), height),
        "crop-top": (0, round(.22*height), width, height),
    }
    copies += [(name, image.crop(bounds), crop_region(box, bounds), 90) for name, bounds in crops.items()]
    for name, bitmap, region, quality in copies:
        with BytesIO() as output:
            bitmap.save(output, format="JPEG", quality=quality)
            yield name, output.getvalue(), region


def evaluate(task, *, fallback=None):
    directory, fixture, grounding = task
    original, _ = load_capture(directory, fixture, "rendered")
    results = {}
    with TemporaryDirectory() as folder:
        header = Path(folder) / "header.png"
        for profile, data, region in variants(original, fixture["region"]):
            start = perf_counter()
            raster = image_page(data)
            expanded_header(raster).save(header)
            preparation_ms = (perf_counter() - start) * 1000
            read = recognize_capture(raster, header, preparation_ms, "tesseract-6", None,
                                     eligible=True, fallback=fallback)
            tokens = read["tokens"]
            confirmation = read["confirmed"]
            exact = region is not None and any(t["text"] == fixture["expected"] and grounding(t["box"], region)
                                                for t in tokens)
            grounded = (region is not None and confirmation is not None and confirmation["value"] == fixture["expected"]
                        and grounding(confirmation["box"], region))
            results[profile] = dict(
                raw_exact=exact, grounded=grounded, confirmed=confirmation is not None,
                po_confusion=bool(confirmation and confirmation["value"] != fixture["expected"]
                                  and confirmation["value"] == fixture["purchaseOrder"]),
                confidence=confidence_share(tokens), local_confidence=local_confidence(tokens),
                status=read["status"], wall_ms=read["wall_ms"], region_present=region is not None,
                added_candidate=read["added_candidate"], ocr_status=read["ocr_status"],
            )
    return results


def summarize(rows, rule):
    return dict(
        global_rule=recapture_metrics(rows, BASE_THRESHOLD),
        local_rule=local_metrics(rows, rule["general"], rule["local"]),
        seen_local_evidence=sum(row["local_confidence"] is not None for row in rows),
        missing_reference_region=sum(not row["region_present"] for row in rows),
        correct_confirmations=sum(row["grounded"] for row in rows),
        false_confirmations=sum(row["confirmed"] and not row["grounded"] for row in rows),
        po_confusions=sum(row["po_confusion"] for row in rows),
        runtime=summarize_runtime(rows),
    )


def check_reserved(reserved, previous):
    cohorts = [manifest(path) for path in (reserved, *previous)]
    documents = [row for cohort in cohorts for row in cohort["documents"]]
    for cohort in cohorts:
        if cohort["revision"] != REVISION or cohort["checksum"] != SHA256 or len(cohort["documents"]) != 40:
            raise ValueError("Unexpected LedgerLens cohort")
    for key in ("id", "sha256"):
        if len({row[key] for row in documents}) != len(documents):
            raise ValueError(f"Overlapping LedgerLens cohorts by {key}")
    selected = cohorts[0]["documents"]
    strata = Counter((row["layout"], bool(row["purchaseOrder"])) for row in selected)
    if len(strata) != 4 or set(strata.values()) != {10}:
        raise ValueError("Unexpected LedgerLens layout and purchase-order mix")
    return selected


def run(development, reserved, previous, jobs):
    dev = check_manifest(development)
    test = check_reserved(reserved, previous)
    counts = Counter()
    chosen = []
    for row in dev:
        if counts[row["layout"]] < 3:
            chosen.append(row)
            counts[row["layout"]] += 1
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        dev_records = list(pool.map(evaluate, [(development, row, inside_region) for row in chosen]))
        dev_rows = [row for record in dev_records for row in record.values()]
        rule = calibrate(dev_rows)
        print(json.dumps(rule), flush=True)
        scored = list(pool.map(evaluate, [(reserved, row, overlap) for row in test]))
    rows = [row for record in scored for row in record.values()]
    total = summarize(rows, rule)
    local = total["local_rule"]
    return dict(
        development_source=dict(revision=FATURA_REVISION, sha256=TRAIN_SHA256, ids=[row["id"] for row in chosen]),
        development=summarize(dev_rows, rule),
        reserved_source=dict(revision=REVISION, sha256=SHA256, documents=[
            {key: row[key] for key in ("id", "sha256", "layout")} for row in test
        ]),
        rule=rule, reserved=total,
        profiles={key: summarize([record[key] for record in scored], rule) for key in scored[0]},
        meets_recapture_criterion=bool(local["readable"] and local["unreadable"]
                                      and local["unnecessary"] <= MAX_FALSE_RATE * local["readable"]
                                      and local["useful"] > .5 * local["unreadable"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--reserved", required=True, type=Path)
    parser.add_argument("--previous", required=True, nargs=2, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    report = run(args.development, args.reserved, args.previous, args.jobs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
