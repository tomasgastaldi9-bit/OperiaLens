"""Compare Paddle and Tesseract header localization on shared Hyperbots rasters."""
import argparse
import hashlib
import json
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from operia.invoice_io import image_page
from operia.ml_v4_number_external import PROFILES, load_capture
from operia.number_cross_engine_benchmark import PADDLE, manifest
from operia.number_header_benchmark import evaluate, summarize
from operia.number_header_reread import (
    confirm_header_number,
    expanded_header,
    locate_header_number,
    project_header_tokens,
)
from operia.pilot import overlap

WORKER = Path("runtimes/paddle/ocr_runner.py")


def score(candidate, fixture, region, *, grounded=overlap):
    if candidate is None:
        return dict(present=False, correct=False, grounded=False, po_confusion=False)
    value = candidate["value"]
    correct = value == fixture["expected"]
    return dict(present=True, correct=correct, grounded=correct and grounded(candidate["box"], region),
                po_confusion=not correct and value == fixture["purchaseOrder"])


def prepare(task):
    directory, fixture, profile, crops = task
    job = None
    located = None
    _, region = load_capture(directory, fixture, profile)

    def read(raster):
        nonlocal job, located
        key = f"{fixture['id']}-{profile}"
        path = crops / f"{key}.png"
        expanded_header(raster).save(path)
        job = dict(id=key, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   profile=profile, split="localization")
        located = locate_header_number(raster)
        return confirm_header_number(raster, located)

    row = evaluate((directory, fixture, profile, "localization"), header_reader=read)
    return row, job, score(located, fixture, region)


def confirm(task):
    directory, fixture, row, reading = task
    if reading is None:
        return row, None, None
    data, region = load_capture(directory, fixture, row["profile"])
    raster = image_page(data)
    start = perf_counter()
    tokens = project_header_tokens(reading["tokens"], raster)
    candidate = locate_header_number(raster, read_header=lambda _: tokens)
    accepted, status = confirm_header_number(raster, candidate)
    overhead = (perf_counter() - start) * 1000
    updated = dict(
        row, header=score(accepted, fixture, region) if accepted else row["agreement"],
        header_added=accepted is not None, status=status,
        header_ms=reading["latency_ms"] + overhead,
    )
    return updated, score(candidate, fixture, region), overhead


def verify_splits(previous, new):
    if [len(m["documents"]) for m in [*previous, new]] != [60, 40, 40, 40]:
        raise ValueError("Unexpected cohort sizes")
    if len({m["checksum"] for m in [*previous, new]}) != 1:
        raise ValueError("Cohorts must use the same dataset")
    rows = [r for m in [*previous, new] for r in m["documents"]]
    for key in ("id", "sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Overlapping invoice cohorts by {key}")


def run(directory, previous, jobs):
    fixtures = manifest(directory)
    verify_splits([manifest(path) for path in previous], fixtures)
    by_id = {f["id"]: f for f in fixtures["documents"]}
    with TemporaryDirectory() as folder:
        crops = Path(folder)
        tasks = [(directory, item, profile, crops) for item in by_id.values() for profile in PROFILES]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            prepared = list(pool.map(prepare, tasks))
            request, response = crops / "request.json", crops / "response.json"
            pending = [job for _, job, _ in prepared if job]
            request.write_text(json.dumps(pending))
            start = perf_counter()
            subprocess.run([str(PADDLE), str(WORKER), str(request), str(response)],
                           check=True, timeout=420)
            batch_ms = (perf_counter() - start) * 1000
            payload = json.loads(response.read_text())
            readings = {row["id"]: row for row in payload.pop("rows")}
            if readings.keys() != {job["id"] for job in pending}:
                raise ValueError("Paddle results do not match eligible pages")
            paired = list(pool.map(confirm, [
                (directory, by_id[row["id"]], row, readings[job["id"]] if job else None)
                for row, job, _ in prepared
            ]))
    summaries = {}
    for profile in PROFILES:
        pairs = [(left, right) for left, right in zip(prepared, paired, strict=True)
                 if left[0]["profile"] == profile]
        t_rows = [left[0] for left, _ in pairs]
        p_rows = [right[0] for _, right in pairs]
        p_times = [r["header_ms"] for r in p_rows if r["header_ms"] is not None]
        ocr_times = [readings[left[1]["id"]]["latency_ms"] for left, _ in pairs if left[1]]
        summaries[profile] = dict(
            tesseract=summarize(t_rows), paddle=summarize(p_rows),
            tesseract_located=dict(sum_scores([left[2] for left, _ in pairs])),
            paddle_located=dict(sum_scores([right[1] for _, right in pairs if right[1] is not None])),
            paddle_warm_header_ms_max=max(p_times) if p_times else None,
            paddle_ocr_ms_median=median(ocr_times) if ocr_times else None,
        )
    qualifies = summaries["degraded"]["paddle"]["gains"] >= 8 and all(
        not (p["paddle"]["new_errors"] or p["paddle"]["lost_grounded"] or p["paddle"]["changed_existing"])
        for p in summaries.values()
    )
    return dict(source_sha256=fixtures["checksum"], chromium=fixtures["chromium"],
                ids=list(by_id), paddle_runtime=dict(payload, batch_wall_ms=batch_ms),
                profiles=summaries, meets_quality_criterion=qualifies)


def sum_scores(scores):
    total = Counter()
    for item in scores:
        total.update(item)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--previous", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    result = run(args.directory, args.previous, args.jobs)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
