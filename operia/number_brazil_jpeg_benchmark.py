"""Screen crop preprocessing and measure the JPEG confirmation through HTTP."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from operia.invoice_io import image_page
from operia.number_brazil_benchmark import TYPES, fixture
from operia.number_brazil_locator import locate_and_read
from operia.number_brazil_worker_benchmark import extra_jpeg, measure, request, samples, server, summarize
from operia.ocr import recognize
from operia.pilot import overlap

CONTROL_PROFILES = ("empty", "competing", "right_cut", "bottom_cut")
JPEG_PROFILES = ("jpeg", "jpeg_heavy", "jpeg_middle")


def prepare(public_root, layouts):
    tasks = samples(public_root, layouts)
    for kind in TYPES:
        for layout in layouts:
            image, truth = fixture(kind, layout, "wrapped_key")
            tasks.append((extra_jpeg(image, scale=.59, quality=37),
                          dict(truth, id=f"{kind}-{layout}-jpeg_middle", profile="jpeg_middle")))
            for profile in CONTROL_PROFILES:
                image, truth = fixture(kind, layout, profile)
                tasks.append((extra_jpeg(image, scale=.59, quality=37),
                              dict(truth, id=f"{kind}-{layout}-jpeg_{profile}", profile=f"jpeg_{profile}")))
    if len({hashlib.sha256(data).hexdigest() for data, _ in tasks}) != len(tasks):
        raise ValueError("Repeated benchmark input")
    return tasks


def transform(image, method):
    if method == "contrast":
        return ImageOps.autocontrast(image, cutoff=.6)
    if method == "sharp":
        return image.filter(ImageFilter.UnsharpMask(radius=1.5, percent=180, threshold=2))
    if method == "otsu":
        _, binary = cv2.threshold(np.asarray(image), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return Image.fromarray(binary)
    return image


def screen(tasks):
    """Keep the original first read and replace only the crop confirmation."""
    configurations = [("original_psm8", "original", 8)]
    configurations.extend((f"{method}_psm10", method, 10) for method in ("original", "contrast", "sharp", "otsu"))
    outputs = {}
    for name, method, psm in configurations:
        total = {"correct": 0, "incorrect": 0, "abstained": 0}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "crop.png"

            def recognize_variant(input_path, **options):
                if options["psm"] == 8 and psm != 8:
                    with Image.open(input_path) as img:
                        processed = transform(img, method)
                        processed.save(path)
                    return recognize(path, **{**options, "psm": psm})
                return recognize(input_path, **options)

            # Supply the same geometry and evidence pipeline as the prototype.
            with patch("operia.number_brazil_locator.recognize", recognize_variant):
                for content, truth in tasks:
                    candidate = locate_and_read(image_page(content))
                    if candidate is None:
                        total["abstained"] += 1
                    elif candidate["value"] == truth["number"] and overlap(candidate["box"], truth["box"]):
                        total["correct"] += 1
                    else:
                        total["incorrect"] += 1
        outputs[name] = total
    return outputs


def compare(tasks):
    runs = []
    for alternate in (False, True):
        with server(True, jpeg_confirmation=alternate) as client, ThreadPoolExecutor(max_workers=2) as pool:
            runs.append(list(pool.map(partial(request, client=client), tasks)))
    rows = [measure(*record) for record in zip(tasks, *runs, strict=True)]
    total = summarize(rows)
    profiles = {profile: summarize([row for row in rows if row["profile"] == profile])
                for profile in dict.fromkeys(row["profile"] for row in rows)}
    jpeg = [row for row in rows if row["profile"] in JPEG_PROFILES]
    jpeg_total = summarize(jpeg)
    by_kind = {kind: summarize([row for row in jpeg if row["kind"] == kind]) for kind in TYPES}
    gates = [key for key in ("wrong_new", "access_keys_new", "cuts_new", "existing_changed", "other_changed")
             if total[key]]
    gates.extend(f"{stage}_{key}" for stage in ("before", "after") for key in ("failed_requests", "over_limit")
                 if total[stage][key])
    if total["after"]["p95_ms"] > 5000:
        gates.append("latency")
    if jpeg_total["gained"] < 3 or not all(value["gained"] for value in by_kind.values()):
        gates.append("jpeg_recovery")
    if any(row["new"] and row["profile"] not in JPEG_PROFILES for row in rows):
        gates.append("change_outside_positive_jpeg")
    return dict(total=total, jpeg=jpeg_total, jpeg_by_kind=by_kind, by_profile=profiles, documents=rows, gate_failures=gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tasks = prepare(args.public_root, (4, 5, 6) if args.development else (7, 8, 9))
    if args.screen:
        if not args.development:
            parser.error("--screen requires the development cohort")
        trial = [(data, truth) for data, truth in tasks if truth["profile"] in JPEG_PROFILES + ("jpeg_empty", "jpeg_competing")]
        report = dict(documents=len(trial), expected=sum(truth["number"] is not None for _, truth in trial),
                      methods=screen(trial))
    else:
        report = compare(tasks)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.check and report.get("gate_failures"):
        raise SystemExit(", ".join(report["gate_failures"]))
