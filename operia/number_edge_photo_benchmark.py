"""Evaluate invoice-edge review after perspective, lighting, and framing changes."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from operia.dataset import degrade, transform
from operia.invoice_inference import inference
from operia.invoice_io import image_page
from operia.invoice_local_recapture_benchmark import check_reserved, crop_region
from operia.ledgerlens_number_cohort import REVISION, SHA256
from operia.ml_v4_number_external import load_capture
from operia.number_column_locator import locate_aligned_column_number
from operia.number_edge_guard import right_edge_features
from operia.number_edge_review_benchmark import SETTINGS, review_counts
from operia.number_header_reread import expanded_header
from operia.number_light_ocr_benchmark import recognize_capture
from operia.number_worker_benchmark import summarize_runtime
from operia.pilot import overlap

ALTERNATIVE_MARGIN = 10


def photo_variants(original, box, region):
    yield "original", original, region, False
    with Image.open(BytesIO(original)) as source:
        gray = np.asarray(source.convert("L"))
    pixels, matrix = degrade(gray, "perspective", 0)
    height, width = pixels.shape
    (evidence,) = transform([{"box": box}], matrix)
    photo_box = evidence["box"]
    shadow = np.linspace(28, 0, width)
    photo = np.clip(pixels - shadow, 0, 255).astype("uint8")
    left, top, bottom = round(.015*width), round(.01*height), round(.96*height)
    right_edges = {
        "photo-full": width,
        "photo-right-51": round(.51*width),
        "photo-right-70": round(.70*width),
        "photo-right-74": round(.74*width),
        "photo-tight-complete": min(width, photo_box[2] + 6),
    }
    for name, right in right_edges.items():
        framed = photo[top:bottom, left:right]
        smaller = cv2.resize(framed, None, fx=.74, fy=.74, interpolation=cv2.INTER_AREA)
        smaller = cv2.GaussianBlur(smaller, (3, 3), .55)
        ok, jpeg = cv2.imencode(".jpg", smaller, [cv2.IMWRITE_JPEG_QUALITY, 68])
        if not ok:
            raise ValueError("JPEG encoding failed")
        bounds = (left, top, right, bottom)
        yield name, jpeg.tobytes(), crop_region(photo_box, bounds), photo_box[2] > right


def review_record(raster, candidate, expected, region, clipped):
    proposed = candidate is not None and candidate["value"] is not None
    if not proposed:
        return dict(grounded=False, prefix_error=False, reference_clipped=clipped, confirmed=False, edge=None)
    value, box = candidate["value"], candidate["box"]
    return dict(
        grounded=value == expected and region is not None and overlap(box, region),
        prefix_error=value != expected and expected.startswith(value),
        reference_clipped=clipped, confirmed=True,
        edge=right_edge_features(raster, box) if box is not None else None,
    )


def evaluate(task):
    directory, fixture = task
    original, region = load_capture(directory, fixture, "rendered")
    results = {}
    with TemporaryDirectory() as tmp:
        header = Path(tmp) / "header.png"
        for profile, blob, region, clipped in photo_variants(original, fixture["region"], region):
            start = perf_counter()
            raster = image_page(blob)
            expanded_header(raster).save(header)
            preparation = (perf_counter() - start) * 1000
            read = recognize_capture(raster, header, preparation, "tesseract-6", None,
                                     eligible=True, fallback=locate_aligned_column_number)
            primary = inference(blob, model="logistic", mode="ocr", inspect_text=False)["fields"]["invoice_number"]
            expected = fixture["expected"]
            results[profile] = dict(
                served=review_record(raster, dict(value=primary["value"], box=primary["evidence_box"]),
                                     expected, region, clipped),
                experimental=review_record(raster, read["confirmed"], expected, region, clipped),
                status=read["status"], wall_ms=read["wall_ms"],
            )
    return results


def compare(rows, margin):
    return {
        route: {str(n): review_counts([row[route] for row in rows], n) for n in (margin, ALTERNATIVE_MARGIN)}
        for route in ("served", "experimental")
    }


def run(directory, previous, jobs):
    fixtures = check_reserved(directory, previous)
    margin = json.loads(SETTINGS.read_text())["rightMargin"]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(evaluate, [(directory, row) for row in fixtures]))
    all_rows = [row for record in records for row in record.values()]
    return dict(
        source=dict(revision=REVISION, checksum=SHA256, documents=[
            {key: row[key] for key in ("id", "layout", "sha256")} for row in fixtures
        ]),
        right_margin=margin, comparison_margin=ALTERNATIVE_MARGIN, reserved=compare(all_rows, margin),
        photo=compare([row for record in records for name, row in record.items()
                       if name.startswith("photo-") and name != "photo-tight-complete"], margin),
        profiles={name: compare([record[name] for record in records], margin) for name in records[0]},
        experimental_runtime=summarize_runtime(all_rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserved", required=True, type=Path)
    parser.add_argument("--previous", required=True, nargs=4, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    result = run(args.reserved, args.previous, args.jobs)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
