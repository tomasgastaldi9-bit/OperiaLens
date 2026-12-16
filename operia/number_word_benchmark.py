"""Compare line and word confirmation on independently generated invoices."""
import argparse
import hashlib
import json
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from operia.header_policy_experiment import DATE_LABEL, ID_VALUE, NUMBER
from operia.invoice_io import image_page
from operia.ledgerlens_number_cohort import SHA256
from operia.ml_v4_number_external import PROFILES, load_capture
from operia.number_cross_engine_benchmark import PADDLE, manifest
from operia.number_header_benchmark import evaluate, summarize
from operia.number_header_reread import expanded_header, locate_header_number, project_header_tokens
from operia.number_paddle_locator_benchmark import WORKER, score
from operia.number_word_confirmation import compare_confirmation
from operia.pilot import overlap
from operia.public_invoice_benchmark import evidence, located_rows

MAX_DET_SIDE = 1600


def prepare(task, *, grounded=overlap, cohort="ledgerlens"):
    directory, fixture, profile, crops = task
    job = None

    def save_header(raster):
        nonlocal job
        key = f"{fixture['id']}-{profile}"
        path = crops / f"{key}.png"
        expanded_header(raster).save(path)
        job = dict(id=key, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   profile=profile, split=cohort)
        return None, "header_queued"

    row = evaluate((directory, fixture, profile, cohort), header_reader=save_header, grounded=grounded)
    return row, job


def locator_diagnosis(tokens, expected, region):
    height = median(t["box"][3]-t["box"][1] for t in tokens) if tokens else 1
    stages = set()
    for text, spans in located_rows(tokens):
        for label in NUMBER.finditer(text):
            value = ID_VALUE.match(text, label.end())
            if value is None or value[0] != expected:
                continue
            box = evidence(spans, *value.span())
            if not overlap(box, region):
                continue
            stages.add("exact_next_to_label")
            if box[0]-evidence(spans, label.start(), label.end())[2] > 6*height:
                stages.add("exceeds_distance")
            tail = text[value.end():].lstrip(" ;|")
            if tail and not (DATE_LABEL.match(tail) or NUMBER.match(tail)):
                stages.add("unsupported_trailing_text")
        if any(t["text"] == expected and overlap(t["box"], region) for _, _, t in spans):
            stages.add("exact_word_at_region")
    return stages


def confirm(task):
    directory, fixture, row, reading = task
    if reading is None:
        return row, row, None, False, 0.0, set()
    data, region = load_capture(directory, fixture, row["profile"])
    raster = image_page(data)
    start = perf_counter()
    tokens = project_header_tokens(reading["tokens"], raster)
    candidate = locate_header_number(raster, read_header=lambda _: tokens)
    before = perf_counter()
    line, word = compare_confirmation(raster, candidate)
    started = perf_counter()

    def record(result):
        status = "confirmed" if result else "unconfirmed_header_read" if candidate else "no_header_candidate"
        return dict(row, header=score(result, fixture, region) if result else row["agreement"],
                    status=status, header_added=result is not None,
                    header_ms=reading["latency_ms"] + (started-start)*1000)

    return (record(line), record(line or word), score(candidate, fixture, region), bool(word and not line),
            (started-before)*1000, locator_diagnosis(tokens, fixture["expected"], region))


def box_gap(first, second):
    if second is None:
        return None
    return max(0, first[1]-second[3], second[1]-first[3])


def read_headers(folder, pending):
    def worker(index):
        request = folder / f"request-{index}.json"
        response = folder / f"response-{index}.json"
        request.write_text(json.dumps(pending[index::2]))
        subprocess.run([str(PADDLE), str(WORKER), str(request), str(response),
                        "--max-det-side", str(MAX_DET_SIDE)], check=True, timeout=600)
        return json.loads(response.read_text())

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(worker, range(2)))
    readings = {row["id"]: row for output in outputs for row in output.pop("rows")}
    return readings, outputs


def run(directory, previous, jobs):
    fixtures = manifest(directory)
    by_id = {r["id"]: r for r in fixtures["documents"]}
    prior = [r for path in previous for r in manifest(path)["documents"]]
    if fixtures["checksum"] != SHA256 or len(by_id) != 40 or len(prior) != 200:
        raise ValueError("Unexpected LedgerLens or Hyperbots cohort")
    if {r["sha256"] for r in by_id.values()} & {r["sha256"] for r in prior}:
        raise ValueError("Repeated image bytes across sources")
    with TemporaryDirectory() as folder:
        crops = Path(folder)
        tasks = [(directory, item, profile, crops) for item in by_id.values() for profile in PROFILES]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            prepared = list(pool.map(prepare, tasks))
            pending = [job for _, job in prepared if job]
            start = perf_counter()
            readings, runtimes = read_headers(crops, pending)
            elapsed = (perf_counter() - start) * 1000
            if readings.keys() != {job["id"] for job in pending}:
                raise ValueError("Unexpected Paddle response")
            paired = list(pool.map(confirm, [
                (directory, by_id[row["id"]], row, readings[job["id"]] if job else None)
                for row, job in prepared
            ]))
    summaries = {}
    for profile in PROFILES:
        group = [item for item in paired if item[1]["profile"] == profile]
        times = [ms for _, _, _, _, ms, _ in group if ms]
        diagnosis = Counter(stage for *_, stages in group for stage in stages)
        summaries[profile] = dict(
            line=summarize([line for line, *_ in group]),
            word=summarize([word for _, word, *_ in group]),
            grounded_locations=sum(located["grounded"] for _, _, located, *_ in group if located),
            locations=sum(located["present"] for _, _, located, *_ in group if located),
            word_only_attempts=sum(added for _, _, _, added, *_ in group),
            word_only_correct=sum(added and word["header"]["grounded"] for _, word, _, added, *_ in group),
            word_only_errors=sum(added and not word["header"]["grounded"] for _, word, _, added, *_ in group),
            lost_line_grounded=sum(line["header"]["grounded"] and not word["header"]["grounded"]
                                   for line, word, *_ in group),
            confirm_ms_median=median(times) if times else None,
            locator_diagnosis=dict(diagnosis),
        )
    po_gaps = [box_gap(r["region"], r["purchase_order_box"]) for r in by_id.values() if r["purchaseOrder"]]
    return dict(
        source_sha256=fixtures["checksum"], revision=fixtures["revision"], ids=list(by_id),
        po_invoices=len(po_gaps), po_box_vertical_gap_px_median=median(po_gaps),
        profiles=summaries, paddle_runtime=dict(workers=runtimes, batch_wall_ms=elapsed, max_det_side=MAX_DET_SIDE),
        meets_quality_criterion=summaries["degraded"]["word_only_correct"] >= 8 and all(
            not (p["word"]["new_errors"] or p["lost_line_grounded"] or p["word"]["changed_existing"])
            for p in summaries.values()
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--previous", type=Path, nargs=5, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    report = run(args.directory, args.previous, args.jobs)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
