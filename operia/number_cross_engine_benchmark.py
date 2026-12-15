"""Measure Tesseract and Paddle confirmation on the same unseen invoice crops."""
import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from time import perf_counter

from operia.date_reread import date_crop
from operia.ml_v4_candidates import crop_value, read_crop
from operia.ml_v4_number_external import PROFILES, load_capture
from operia.number_header_benchmark import evaluate, summarize
from operia.number_header_reread import locate_header_number
from operia.pilot import overlap

PADDLE = Path("runtimes/paddle/.venv/bin/python")
WORKER = Path("runtimes/paddle/recognize_crops.py")


def prepare(job):
    directory, fixture, profile, crops = job
    candidate = None
    crop_path = None
    tess_ms = None

    def read(raster):
        nonlocal candidate, crop_path, tess_ms
        try:
            candidate = locate_header_number(raster)
            if candidate is None:
                return None, "no_header_candidate"
            crop = date_crop(raster, candidate["box"])
            if crop is None:
                return None, "invalid_crop"
            path = crops / f"{fixture['id']}-{profile}.png"
            crop.save(path)
            crop_path = path
            start = perf_counter()
            try:
                second = crop_value("invoice_number", read_crop(crop)["text"])
            finally:
                tess_ms = (perf_counter()-start)*1000
        except (OSError, SubprocessError):
            return None, "ocr_failed"
        if second == candidate["value"]:
            return candidate, "confirmed"
        return None, "unconfirmed_header_read"

    row = evaluate((directory, fixture, profile, "confirmation"), header_reader=read)
    if crop_path is None:
        return row, None
    _, box = load_capture(directory, fixture, profile)
    value = candidate["value"]
    return row, dict(
        id=crop_path.stem, path=str(crop_path), sha256=hashlib.sha256(crop_path.read_bytes()).hexdigest(),
        candidate=value, correct=value == fixture["expected"],
        grounded=value == fixture["expected"] and overlap(candidate["box"], box),
        po_confusion=value != fixture["expected"] and value == fixture["purchaseOrder"],
        tess_ms=tess_ms,
    )


def apply_confirmation(row, crop, reading):
    value = crop_value("invoice_number", reading) if crop else None
    accepted = value is not None and value == crop["candidate"]
    return {
        **row,
        "header": dict(present=True, correct=crop["correct"], grounded=crop["grounded"],
                       po_confusion=crop["po_confusion"]) if accepted else row["agreement"],
        "header_added": accepted,
        "status": ("confirmed" if accepted else "unconfirmed_header_read") if crop else row["status"],
    }


def manifest(directory):
    return json.loads((directory / "manifest.json").read_text())


def verify_cohorts(current, previous):
    if [len(m["documents"]) for m in (*previous, current)] != [60, 40, 40]:
        raise ValueError("Unexpected Hyperbots cohort sizes")
    if len({m["checksum"] for m in (*previous, current)}) != 1:
        raise ValueError("Hyperbots source hashes differ")
    all_documents = [r for m in (*previous, current) for r in m["documents"]]
    for key in ("id", "sha256"):
        if len({r[key] for r in all_documents}) != len(all_documents):
            raise ValueError(f"Overlapping Hyperbots cohorts by {key}")


def run(directory, development, reserved, jobs):
    current = manifest(directory)
    verify_cohorts(current, (manifest(development), manifest(reserved)))
    with TemporaryDirectory() as temporary:
        crops = Path(temporary)
        tasks = [(directory, fixture, profile, crops)
                 for fixture in current["documents"] for profile in PROFILES]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            prepared = list(pool.map(prepare, tasks))
        selections = [crop for _, crop in prepared if crop]
        request, response = crops / "request.json", crops / "response.json"
        request.write_text(json.dumps(selections))
        subprocess.run([str(PADDLE), str(WORKER), str(request), str(response)],
                       check=True, timeout=180)
        analyzed = json.loads(response.read_text())
    reads = {r["id"]: r for r in analyzed.pop("rows")}
    if reads.keys() != {r["id"] for r in selections}:
        raise ValueError("Paddle result set does not match the frozen crops")
    result = {}
    for profile in PROFILES:
        group = [(row, crop) for row, crop in prepared if row["profile"] == profile]
        tess = [row for row, _ in group]
        paddle = [apply_confirmation(row, crop, reads[crop["id"]]["text"] if crop else None)
                  for row, crop in group]
        attempted = [crop for _, crop in group if crop]
        tess_times = [crop["tess_ms"] for crop in attempted if crop["tess_ms"] is not None]
        paddle_summary = summarize(paddle)
        # Only the crop recognizers are timed independently in the two runtimes.
        del paddle_summary["header_ms_median"]
        result[profile] = dict(tesseract=summarize(tess), paddle=paddle_summary,
            crops=len(attempted), grounded_header_candidates=sum(c["grounded"] for c in attempted),
            correct_tesseract_gains_lost=sum(
                t["header_added"] and t["header"]["grounded"] and not p["header"]["grounded"]
                for t, p in zip(tess, paddle, strict=True)
            ),
            tesseract_crop_ms_median=median(tess_times) if tess_times else None,
            paddle_crop_ms_median=median(reads[c["id"]]["latency_ms"] for c in attempted) if attempted else None,
        )
    degraded = result["degraded"]["paddle"]
    qualifies = degraded["gains"] >= 8 and all(
        not (p["paddle"]["new_errors"] or p["paddle"]["lost_grounded"] or p["paddle"]["changed_existing"])
        for p in result.values()
    )
    return dict(source_sha256=current["checksum"], chromium=current["chromium"],
                ids=[r["id"] for r in current["documents"]], paddle_runtime=analyzed,
                by_profile=result, meets_local_trial_criterion=qualifies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "development", "reserved", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    result = run(args.directory, args.development, args.reserved, args.jobs)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
