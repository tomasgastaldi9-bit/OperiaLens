"""Measure a right-edge guard on paired clipped and complete invoice numbers."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image

from operia.external_header_benchmark import REVISION, TRAIN_SHA256, inside_region
from operia.invoice_capture_quality_benchmark import confidence_share, count_recapture
from operia.invoice_io import image_page
from operia.invoice_local_recapture_benchmark import crop_region, local_confidence, local_recapture, variants
from operia.invoice_recapture_recheck import check_fatura, meets_criterion
from operia.ml_v4_number_external import load_capture
from operia.number_column_locator import locate_aligned_column_number
from operia.number_edge_guard import near_truncated_edge, right_edge_features
from operia.number_header_reread import expanded_header
from operia.number_light_ocr_benchmark import check_manifest, recognize_capture
from operia.number_worker_benchmark import summarize_runtime

RECAPTURE = (.35, 50)
DISTANCE_CONTROL = (5, 0)
MARGINS = (2.5, 5, 7.5, 10)
INK = (.05, .10, .20, .30)


def edge_variants(original, box):
    with Image.open(BytesIO(original)) as image:
        source = image.convert("RGB")
    width, height = source.size
    left, _, right, _ = box
    ends = {
        "edge-cut-80": left + .80 * (right-left),
        "edge-cut-94": left + .94 * (right-left),
        "edge-complete-2": right + 2,
        "edge-complete-5": right + 5,
    }
    for profile, end in ends.items():
        boundary = min(width, max(1, round(end)))
        bounds = (0, 0, boundary, height)
        with BytesIO() as output:
            source.crop(bounds).save(output, format="JPEG", quality=90)
            yield profile, output.getvalue(), crop_region(box, bounds), box[2] > boundary


def evaluate(task):
    directory, fixture = task
    data, _ = load_capture(directory, fixture, "rendered")
    with Image.open(BytesIO(data)) as image:
        fixed_clips = fixture["region"][2] > round(.72 * image.width)
    photo = [(name, image, region, name == "crop-right" and fixed_clips)
             for name, image, region in variants(data, fixture["region"])]
    records = {}
    with TemporaryDirectory() as directory:
        header = Path(directory) / "header.png"
        for profile, image, region, clipped in (*photo, *edge_variants(data, fixture["region"])):
            start = perf_counter()
            raster = image_page(image)
            expanded_header(raster).save(header)
            setup = (perf_counter() - start) * 1000
            read = recognize_capture(raster, header, setup, "tesseract-6", None,
                                     eligible=True, fallback=locate_aligned_column_number)
            tokens = read["tokens"]
            confirmed = read["confirmed"]
            exact = region is not None and any(t["text"] == fixture["expected"] and inside_region(t["box"], region)
                                               for t in tokens)
            grounded = bool(confirmed and region is not None and confirmed["value"] == fixture["expected"]
                            and inside_region(confirmed["box"], region))
            prefix_error = bool(confirmed and confirmed["value"] != fixture["expected"]
                                and fixture["expected"].startswith(confirmed["value"]))
            start_guard = perf_counter()
            edge = right_edge_features(raster, confirmed["box"]) if confirmed else None
            elapsed = read["wall_ms"] + (perf_counter() - start_guard) * 1000
            records[profile] = dict(
                raw_exact=exact, grounded=grounded, confirmed=confirmed is not None,
                prefix_error=prefix_error, reference_clipped=clipped, edge=edge,
                confidence=confidence_share(tokens), local_confidence=local_confidence(tokens),
                status=read["status"], wall_ms=elapsed,
            )
    return records


def decision_counts(rows, margin, ink):
    outcomes = [(row, near_truncated_edge(row["edge"], margin, ink)) for row in rows]
    return dict(
        captures=len(rows), blocked=sum(block for _, block in outcomes),
        prefix_errors=sum(row["prefix_error"] and row["reference_clipped"] for row in rows),
        prefix_errors_blocked=sum(block and row["prefix_error"] and row["reference_clipped"]
                                  for row, block in outcomes),
        all_errors=sum(row["confirmed"] and not row["grounded"] for row in rows),
        errors_blocked=sum(block and row["confirmed"] and not row["grounded"] for row, block in outcomes),
        correct_before=sum(row["grounded"] for row in rows),
        correct_lost=sum(block and row["grounded"] for row, block in outcomes),
        correct_within_5=sum(row["grounded"] and row["edge"]["margin"] <= 5 for row in rows),
        recapture_before=count_recapture((row, local_recapture(row, *RECAPTURE)) for row in rows),
        recapture_after=count_recapture((row, local_recapture(dict(row, confirmed=row["confirmed"] and not block),
                                                             *RECAPTURE)) for row, block in outcomes),
        recapture_with_edge=count_recapture(
            (row, block or local_recapture(row, *RECAPTURE)) for row, block in outcomes
        ),
    )


def calibrate(rows):
    candidates = [(margin, ink, decision_counts(rows, margin, ink)) for margin, ink in product(MARGINS, INK)]
    candidates.append((0, 1.01, decision_counts(rows, 0, 1.01)))
    margin, ink, metrics = max((item for item in candidates if not item[2]["correct_lost"]),
                               key=lambda item: (item[2]["prefix_errors_blocked"], item[2]["errors_blocked"],
                                                 -item[0], item[1]))
    return dict(margin=margin, ink=ink, metrics=metrics)


def run(development, reserved, previous, jobs):
    dev = check_manifest(development)
    test = check_fatura(reserved, (development, *previous))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        trained = list(pool.map(evaluate, [(development, row) for row in dev]))
        rule = calibrate([row for result in trained for row in result.values()])
        print(json.dumps(rule), flush=True)
        tested = list(pool.map(evaluate, [(reserved, row) for row in test]))
    settings = (rule["margin"], rule["ink"])
    all_rows = [row for record in tested for row in record.values()]
    photo_rows = [row for record in tested for name, row in record.items() if not name.startswith("edge-")]
    result = decision_counts(all_rows, *settings)
    photo = decision_counts(photo_rows, *settings)
    timing = summarize_runtime(all_rows)
    return dict(
        revision=REVISION, checksum=TRAIN_SHA256, rule=rule,
        development_ids=[row["id"] for row in dev],
        reserved_documents=[{key: row[key] for key in ("id", "layout", "sha256")} for row in test],
        distance_only=decision_counts(all_rows, *DISTANCE_CONTROL),
        reserved=result, photos=photo, runtime=timing,
        profiles={profile: decision_counts([doc[profile] for doc in tested], *settings) for profile in tested[0]},
        passes_edge=bool(result["prefix_errors"] and result["correct_within_5"] and not result["correct_lost"]
                         and result["prefix_errors"] == result["prefix_errors_blocked"]),
        passes_recapture={name: meets_criterion(photo[name], 0)
                          for name in ("recapture_before", "recapture_after", "recapture_with_edge")},
        passes_stage=timing["statuses"] == {"ok": len(all_rows)}
        and timing["wall_ms_p95"] <= 25000 and all(row["wall_ms"] <= 25000 for row in all_rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--reserved", type=Path, required=True)
    parser.add_argument("--previous", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    result = run(args.development, args.reserved, args.previous, args.jobs)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
