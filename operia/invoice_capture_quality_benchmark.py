"""Measure invoice-number readability under scale and JPEG changes."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image

from operia.external_header_benchmark import REVISION, TRAIN_SHA256, inside_region
from operia.invoice_io import image_page
from operia.ml_v4_number_external import load_capture
from operia.number_header_reread import expanded_header
from operia.number_light_ocr_benchmark import check_manifest, recognize_capture
from operia.number_worker_benchmark import summarize_runtime

DEFAULT_COPY = "55-q35"
COPIES = tuple(product((55, 70, 85, 100), (35, 70, 90)))
THRESHOLDS = tuple(n / 20 for n in range(21))
CONFIDENT_WORD = 80
MAX_FALSE_RATE = .10


def confidence_share(tokens):
    return sum(t["confidence"] >= CONFIDENT_WORD for t in tokens) / len(tokens) if tokens else 0


def capture_variants(original):
    yield "original", original
    with Image.open(BytesIO(original)) as bitmap:
        rgb = bitmap.convert("RGB")
        for scale, quality in COPIES:
            size = tuple(max(1, round(side * scale / 100)) for side in rgb.size)
            resized = rgb.resize(size, Image.Resampling.LANCZOS)
            with BytesIO() as output:
                resized.save(output, format="JPEG", quality=quality)
                yield f"{scale}-q{quality}", output.getvalue()


def evaluate(task):
    directory, fixture = task
    original, region = load_capture(directory, fixture, "rendered")
    records = {}
    with TemporaryDirectory() as folder:
        header = Path(folder) / "header.png"
        for profile, data in capture_variants(original):
            start = perf_counter()
            raster = image_page(data)
            expanded_header(raster).save(header)
            preparation_ms = (perf_counter() - start) * 1000
            read = recognize_capture(raster, header, preparation_ms, "tesseract-6", None, eligible=True)
            tokens = read["tokens"]
            exact = any(t["text"] == fixture["expected"] and inside_region(t["box"], region) for t in tokens)
            confirmation = read["confirmed"]
            grounded = (confirmation is not None and confirmation["value"] == fixture["expected"]
                        and inside_region(confirmation["box"], region))
            records[profile] = dict(
                raw_exact=exact, grounded=grounded, confirmed=confirmation is not None,
                value=confirmation["value"] if confirmation else None,
                confidence=confidence_share(tokens), status=read["status"], wall_ms=read["wall_ms"],
                bytes=len(data),
            )
    return records


def should_recapture(row, threshold):
    return row["status"] == "ok" and not row["confirmed"] and row["confidence"] < threshold


def recapture_metrics(rows, threshold):
    return count_recapture((row, should_recapture(row, threshold)) for row in rows)


def count_recapture(attempts):
    attempts = list(attempts)
    return dict(
        readable=sum(row["raw_exact"] for row, _ in attempts),
        unreadable=sum(not row["raw_exact"] for row, _ in attempts),
        requested=sum(ask for _, ask in attempts),
        unnecessary=sum(ask and row["raw_exact"] for row, ask in attempts),
        useful=sum(ask and not row["raw_exact"] for row, ask in attempts),
        missed_unreadable=sum(not ask and not row["raw_exact"] for row, ask in attempts),
    )


def calibrate(rows):
    candidates = [(threshold, recapture_metrics(rows, threshold)) for threshold in THRESHOLDS]
    feasible = [(cutoff, counts) for cutoff, counts in candidates
                if counts["unnecessary"] <= MAX_FALSE_RATE * counts["readable"]]
    threshold, metrics = max(feasible, key=lambda pair: (pair[1]["useful"], -pair[1]["unnecessary"], -pair[0]))
    return dict(threshold=threshold, metrics=metrics)


def summarize(records, threshold):
    all_rows = [row for record in records for row in record.values()]
    profiles = {}
    for profile in records[0]:
        rows = [record[profile] for record in records]
        originals = [record["original"] for record in records]
        paired = list(zip(rows, originals, strict=True))
        profiles[profile] = dict(
            **recapture_metrics(rows, threshold), total=len(rows),
            confirmed_correct=sum(row["grounded"] for row in rows),
            false_confirmations=sum(row["confirmed"] and not row["grounded"] for row in rows),
            raw_saved_by_original=sum(original["raw_exact"] and not row["raw_exact"] for row, original in paired),
            confirmed_saved_by_original=sum(original["grounded"] and not row["grounded"] for row, original in paired),
            confirmed_lost_by_original=sum(row["grounded"] and not original["grounded"] for row, original in paired),
            new_errors_from_original=sum(original["confirmed"] and not original["grounded"]
                                         and (row["value"] != original["value"] or row["grounded"])
                                         for row, original in paired),
            recapture_avoidable_with_original=sum(should_recapture(row, threshold) and original["raw_exact"]
                                                  for row, original in paired),
            total_bytes=sum(row["bytes"] for row in rows),
            runtime=summarize_runtime(rows),
        )
    return dict(profiles=profiles, combined=recapture_metrics(all_rows, threshold),
                no_confirmation_comparator=recapture_metrics(all_rows, 1.01))


def run(development, reserved, jobs):
    dev = check_manifest(development)
    test = check_manifest(reserved)
    for key in ("id", "sha256"):
        if {row[key] for row in dev} & {row[key] for row in test}:
            raise ValueError(f"Shared FATURA2 {key} between development and reserved")
    counts = Counter()
    chosen = []
    for row in dev:
        if counts[row["layout"]] < 3:
            chosen.append(row)
            counts[row["layout"]] += 1
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        calibration_rows = list(pool.map(evaluate, [(development, row) for row in chosen]))
        rule = calibrate([row for record in calibration_rows for row in record.values()])
        print(json.dumps(rule), flush=True)
        records = list(pool.map(evaluate, [(reserved, row) for row in test]))
    results = summarize(records, rule["threshold"])
    contrast = results["profiles"][DEFAULT_COPY]
    preserves_quality = (contrast["confirmed_saved_by_original"] >= 8
                         and not (contrast["new_errors_from_original"] or contrast["confirmed_lost_by_original"]))
    return dict(revision=REVISION, checksum=TRAIN_SHA256, threshold_calibration=rule,
                development_ids=[row["id"] for row in chosen],
                reserved_documents=[{key: row[key] for key in ("id", "sha256", "layout")} for row in test],
                default_copy=DEFAULT_COPY, reserved=results, preserves_quality=preserves_quality)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--reserved", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    report = run(args.development, args.reserved, args.jobs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
