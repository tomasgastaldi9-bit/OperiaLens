"""Compare the Brazilian invoice pilot on pinned public examples over HTTP."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from math import cos, radians, sin
from pathlib import Path

from PIL import Image

from operia.dataset import SIZE
from operia.external_header_benchmark import inside_region
from operia.invoice_io import canonical_box, pdf_page
from operia.number_brazil_worker_benchmark import LIMIT_MS, ROOT, extra_jpeg, request, server
from operia.number_locale_benchmark import png
from operia.pilot import overlap

MANIFEST = ROOT / "reports/ml_v4/invoice_number_brazil_external_manifest.json"
MODES = ("baseline", "pilot", "pilot_jpeg")
COMPLETE = ("pdf", "jpeg_64", "jpeg_53")


def checked_bytes(root, path, expected_sha256):
    data = (root / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"Unexpected bytes for {path}")
    return data


def rotated_jpeg(raster, truth, angle):
    width, height = raster.size
    cosine, sine = cos(radians(angle)), sin(radians(angle))
    rotated = raster.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255)

    def rotate_box(box):
        left, top, right, bottom = box
        corners = [(x * width / SIZE[0] - width / 2, y * height / SIZE[1] - height / 2)
                   for x in (left, right) for y in (top, bottom)]
        xs = [rotated.width / 2 + cosine * x + sine * y for x, y in corners]
        ys = [rotated.height / 2 - sine * x + cosine * y for x, y in corners]
        if min(xs) < 0 or max(xs) > rotated.width or min(ys) < 0 or max(ys) > rotated.height:
            raise ValueError(f"Rotation would clip annotated evidence for {truth['id']}")
        return canonical_box((min(xs), min(ys), max(xs), max(ys)), *rotated.size)

    return extra_jpeg(png(rotated), scale=.64, quality=42), dict(
        truth, profile=f"jpeg_tilt_{angle:+d}", box=rotate_box(truth["box"]),
        access=[rotate_box(box) for box in truth["access"]],
        other_number_boxes=[rotate_box(box) for box in truth["other_number_boxes"]],
    )


def variants(data, truth, *, angles=()):
    with pdf_page(data, inspect_text=False) as (raster, _, _):
        original = png(raster)
        if "raster_sha256" in truth and hashlib.sha256(original).hexdigest() != truth["raster_sha256"]:
            raise ValueError(f"Unexpected rendered page for {truth['id']}")
        top, bottom = (round(truth[key] * raster.height / SIZE[1]) for key in ("crop_top", "crop_bottom"))
        partial_image = raster.crop((0, top, raster.width, bottom))
    for name, content in (("pdf", data), ("jpeg_64", extra_jpeg(original, scale=.64, quality=42)),
                          ("jpeg_53", extra_jpeg(original))):
        yield content, dict(truth, profile=name)
    for angle in angles:
        yield rotated_jpeg(raster, truth, angle)

    def adjusted(box):
        pixels = [(coordinate * raster.size[i % 2] / SIZE[i % 2]) - (top if i % 2 else 0)
                  for i, coordinate in enumerate(box)]
        return canonical_box(pixels, *partial_image.size)

    keys = [adjusted(box) for box in truth["access"]]
    if (any(not truth["crop_top"] <= box[1] < box[3] <= truth["crop_bottom"] for box in truth["access"])
            or any(adjusted(box) for box in truth["other_number_boxes"])):
        raise ValueError(f"Partial view does not isolate the key from other number copies for {truth['id']}")
    if not truth["box"][1] < truth["crop_bottom"] < truth["box"][3]:
        raise ValueError(f"Partial view does not truncate the number in {truth['id']}")
    yield extra_jpeg(png(partial_image), scale=.64, quality=42), dict(
        truth, profile="partial", number=None, box=None, other_number_boxes=[], access=keys,
    )


def load(root, manifest_path=MANIFEST, *, angles=()):
    manifest = json.loads(manifest_path.read_text())
    sources = set()
    tasks = []
    for truth in manifest:
        data = ((root / truth["path"]).read_bytes() if "raster_sha256" in truth
                else checked_bytes(root, truth["path"], truth["sha256"]))
        checked_bytes(root, truth["reference_path"], truth["reference_sha256"])
        fingerprint = truth.get("raster_sha256", truth.get("sha256"))
        if fingerprint in sources:
            raise ValueError("Repeated source PDF")
        sources.add(fingerprint)
        tasks.extend(variants(data, truth, angles=angles))
    if len({hashlib.sha256(data).hexdigest() for data, _ in tasks}) != len(tasks):
        raise ValueError("Repeated benchmark input")
    return tasks


def assess(response, truth):
    result = {key: response[key] for key in ("status", "wall_ms")}
    fields = response["fields"]
    if fields is None:
        return dict(result, outcome="failed", access_key=False, number_copy=False)
    number = fields["invoice_number"]
    value, box = number["value"], number["evidence_box"]
    if value is None:
        outcome = "correct_blank" if truth["number"] is None else "abstained"
    elif truth["number"] is not None and value == truth["number"] and overlap(box, truth["box"]):
        outcome = "correct_number"
    else:
        outcome = "incorrect_suggestion"
    return dict(result, outcome=outcome, access_key=any(inside_region(box, key) for key in truth["access"]),
                number_copy=bool(value is not None and value == truth["number"]
                                 and any(overlap(box, item) for item in truth["other_number_boxes"])))


def measure(task, baseline, pilot, jpeg):
    data, truth = task
    comparison = dict(zip(MODES, (baseline, pilot, jpeg), strict=True))
    assessments = {mode: assess(response, truth) for mode, response in comparison.items()}
    prior = baseline["fields"]
    differences = {}
    for mode in MODES[1:]:
        current = comparison[mode]["fields"]
        fields_available = prior is not None and current is not None
        differences[mode] = dict(
            replaced=bool(fields_available and prior["invoice_number"]["value"] is not None
                          and current["invoice_number"] != prior["invoice_number"]),
            other_changed=bool(fields_available and any(
                value != current[field] for field, value in prior.items() if field != "invoice_number"
            )),
        )
    return dict(id=truth["id"], profile=truth["profile"], kind=truth["kind"],
                generator=truth["generator"], sha256=hashlib.sha256(data).hexdigest(), differences=differences,
                **assessments)


def summarize(rows):
    steps = {}
    for mode in MODES:
        times = sorted(row[mode]["wall_ms"] for row in rows)
        steps[mode] = dict(
            correct_numbers=sum(row[mode]["outcome"] == "correct_number" for row in rows),
            correct_blanks=sum(row[mode]["outcome"] == "correct_blank" for row in rows),
            incorrect_suggestions=sum(row[mode]["outcome"] == "incorrect_suggestion" for row in rows),
            new_incorrect=sum(row[mode]["outcome"] == "incorrect_suggestion"
                              and row["baseline"]["outcome"] != "incorrect_suggestion" for row in rows),
            access_keys=sum(row[mode]["access_key"] for row in rows),
            number_copies=sum(row[mode]["number_copy"] for row in rows),
            failed_requests=sum(row[mode]["status"] != 200 for row in rows),
            request_over_limit=sum(time > LIMIT_MS for time in times),
            p95_ms=times[(95 * len(times) + 99)//100 - 1],
            max_ms=times[-1],
        )
        if mode != "baseline":
            steps[mode].update(
                replaced=sum(row["differences"][mode]["replaced"] for row in rows),
                other_changed=sum(row["differences"][mode]["other_changed"] for row in rows),
            )
    return dict(documents=len(rows), complete=sum(row["profile"] in COMPLETE for row in rows), **steps)


def run(root, manifest_path=MANIFEST):
    tasks = load(root, manifest_path)
    runs = []
    for enabled, jpeg_confirmation in ((False, False), (True, False), (True, True)):
        with server(enabled, jpeg_confirmation=jpeg_confirmation) as client, ThreadPoolExecutor(max_workers=2) as pool:
            runs.append(list(pool.map(partial(request, client=client), tasks)))
    rows = [measure(*items) for items in zip(tasks, *runs, strict=True)]
    total = summarize(rows)
    profiles = {profile: summarize([row for row in rows if row["profile"] == profile])
                for profile in COMPLETE + ("partial",)}
    kinds = {kind: summarize([row for row in rows if row["kind"] == kind])
             for kind in dict.fromkeys(row["kind"] for row in rows)}
    candidate = total["pilot_jpeg"]
    failures = [field for field in ("new_incorrect", "access_keys", "failed_requests", "request_over_limit",
                                   "replaced", "other_changed") if candidate[field]]
    if candidate["p95_ms"] > 5000:
        failures.append("p95")
    if profiles["partial"]["pilot_jpeg"]["incorrect_suggestions"]:
        failures.append("incomplete_capture")
    for kind, report in kinds.items():
        if report["pilot_jpeg"]["correct_numbers"] <= report["baseline"]["correct_numbers"]:
            failures.append(f"{kind}_no_gain")
        if report["pilot_jpeg"]["correct_numbers"] * 2 < report["complete"]:
            failures.append(f"{kind}_under_half_coverage")
    return dict(total=total, by_profile=profiles, by_kind=kinds, activation_gate_failures=failures, documents=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run(args.root, args.manifest)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.check and report["activation_gate_failures"]:
        raise SystemExit(", ".join(report["activation_gate_failures"]))
