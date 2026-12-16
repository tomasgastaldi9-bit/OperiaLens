"""Compare bounded OCR engines before and after invoice-number association."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from operia.external_header_benchmark import REVISION, TRAIN_SHA256, inside_region
from operia.invoice_io import image_page
from operia.ml_v4_number_external import PROFILES, load_capture
from operia.number_column_locator import locate_column_number
from operia.number_cross_engine_benchmark import manifest
from operia.number_header_benchmark import evaluate, summarize
from operia.number_header_reread import expanded_header, locate_header_number, project_header_tokens
from operia.number_paddle_locator_benchmark import score
from operia.number_word_confirmation import compare_confirmation
from operia.number_worker_benchmark import WALL_SECONDS, run_limited, summarize_runtime
from operia.ocr import parse_tsv

TESSERACT = ("tesseract-6", "tesseract-11")
RAPID = ("rapid-960", "rapid-1536")
ENGINE_GROUPS = (TESSERACT, RAPID)
RAPID_RUNNER = Path("runtimes/rapid/ocr_runner.py")


def read_tesseract(path, psm, wall_seconds):
    status, elapsed, stdout = run_limited(["tesseract", str(path), "stdout", "-l", "eng",
                                           "--oem", "1", "--psm", str(psm), "--dpi", "300", "tsv"],
                                         wall_seconds=wall_seconds)
    tokens, lines = parse_tsv(stdout) if status == "ok" else ([], {})
    return status, elapsed, tokens, "\n".join(" ".join(words) for words in lines.values())


def read_header(path, method, rapid_python, wall_seconds):
    engine, option = method.split("-")
    if engine == "tesseract":
        status, elapsed, tokens, _ = read_tesseract(path, option, wall_seconds)
    else:
        status, elapsed, stdout = run_limited([str(rapid_python), str(RAPID_RUNNER), str(path), option],
                                             wall_seconds=wall_seconds)
        tokens = json.loads(stdout) if status == "ok" else []
    return status, elapsed, tokens


def recognize_capture(raster, header, preparation_ms, method, rapid_python, *, eligible, fallback=None):
    start = perf_counter()
    deadline = start + WALL_SECONDS - preparation_ms / 1000
    ocr_status, ocr_ms, raw = read_header(header, method, rapid_python, deadline - perf_counter())
    status = ocr_status
    tokens = project_header_tokens(raw, raster)
    candidate = None
    confirmed = None
    added_candidate = False
    crop_status = None
    if status == "ok" and eligible:
        candidate = locate_header_number(raster, read_header=lambda _: tokens) or locate_column_number(tokens)
        if candidate is None and fallback is not None:
            candidate = fallback(tokens)
            added_candidate = candidate is not None
        if candidate is not None:
            def read_crop(crop):
                nonlocal crop_status
                png = header.with_name("confirmation.png")
                crop.save(png)
                crop_status, _, words, text = read_tesseract(png, 7, deadline - perf_counter())
                return dict(tokens=words, text=text)

            _, confirmed = compare_confirmation(raster, candidate, read=read_crop)
    stage_ms = (perf_counter() - start) * 1000 + preparation_ms
    if stage_ms > WALL_SECONDS * 1000:
        status = "stage_deadline"
        confirmed = None
    elif crop_status not in (None, "ok"):
        status = f"confirmation_{crop_status}"
    return dict(tokens=tokens, candidate=candidate, confirmed=confirmed, ocr_ms=ocr_ms,
                ocr_status=ocr_status, wall_ms=stage_ms, status=status, added_candidate=added_candidate)


def evaluate_capture(task, *, methods, rapid_python):
    directory, fixture, profile = task
    data, region = load_capture(directory, fixture, profile)
    raster = image_page(data)
    base = evaluate((directory, fixture, profile, "fatura2"),
                    header_reader=lambda _: (None, "header_eligible"), grounded=inside_region)
    eligible = base["status"] == "header_eligible"
    results = {}
    with TemporaryDirectory() as folder:
        header = Path(folder) / "header.png"
        start = perf_counter()
        expanded_header(raster).save(header)
        preparation_ms = (perf_counter() - start) * 1000
        for method in methods:
            reading = recognize_capture(raster, header, preparation_ms, method, rapid_python, eligible=eligible)
            tokens = reading["tokens"]
            exact = any(t["text"] == fixture["expected"] and inside_region(t["box"], region) for t in tokens)
            candidate = reading["candidate"]
            confirmed = reading["confirmed"]
            stage_ms = reading["wall_ms"]
            status = reading["status"]
            if not eligible:
                stage = base["status"]
            elif status != "ok":
                stage = status
            elif confirmed:
                stage = "confirmed"
            else:
                stage = "unconfirmed" if candidate else "no_candidate"
            header_score = score(confirmed, fixture, region, grounded=inside_region) if confirmed else base["agreement"]
            result = dict(base, header=header_score, header_added=bool(confirmed),
                          header_ms=stage_ms if eligible else None, status=stage)
            results[method] = dict(
                row=result, raw_exact=exact, ocr_ms=reading["ocr_ms"], ocr_status=reading["ocr_status"],
                wall_ms=stage_ms, status=status,
                eligible=eligible, candidate_grounded=score(candidate, fixture, region, grounded=inside_region)["grounded"],
            )
    return results


def summarize_methods(results, methods):
    summaries = {}
    for method in methods:
        records = [record[method] for record in results]
        for profile in PROFILES:
            group = [row for row in records if row["row"]["profile"] == profile]
            if not group:
                continue
            eligible = [item for item in group if item["eligible"]]
            summaries.setdefault(method, {})[profile] = dict(
                suggestions=summarize([item["row"] for item in group]),
                raw_exact=sum(item["raw_exact"] for item in group),
                eligible_raw_exact=sum(item["raw_exact"] for item in eligible),
                candidates_grounded=sum(item["candidate_grounded"] for item in eligible),
                bounded_ocr=summarize_runtime([dict(item, wall_ms=item["ocr_ms"], status=item["ocr_status"])
                                              for item in group]),
                eligible_stage=summarize_runtime(eligible),
            )
    return summaries


def best_method(engine, development):
    def rank(method):
        row = development[method]["degraded"]
        ocr = row["bounded_ocr"]
        return (-ocr["statuses"].get("ok", 0), -row["raw_exact"], row["suggestions"]["new_errors"],
                -row["suggestions"]["gains"], ocr["wall_ms_p95"])

    return min(engine, key=rank)


def check_manifest(directory):
    data = manifest(directory)
    docs = data["documents"]
    if data["revision"] != REVISION or data["checksum"] != TRAIN_SHA256 or len(docs) != 40:
        raise ValueError("Unexpected FATURA2 source")
    if sorted(Counter(row["layout"] for row in docs).values()) != [8] * 5:
        raise ValueError("Expected five designs of eight invoices")
    for key in ("id", "sha256"):
        if len({row[key] for row in docs}) != 40:
            raise ValueError(f"Duplicate FATURA2 {key}")
    return docs


def run(development, reserved, rapid_python, jobs):
    dev = check_manifest(development)
    test = check_manifest(reserved)
    for key in ("id", "sha256"):
        if {row[key] for row in dev} & {row[key] for row in test}:
            raise ValueError(f"Shared FATURA2 {key} between development and reserved")
    chosen = []
    counts = Counter()
    for row in dev:
        if counts[row["layout"]] < 3:
            chosen.append(row)
            counts[row["layout"]] += 1
    configs = (*TESSERACT, *RAPID)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(partial(evaluate_capture, methods=configs, rapid_python=rapid_python),
                                [(development, row, "degraded") for row in chosen]))
        tuning = summarize_methods(results, configs)
        winners = tuple(best_method(engine, tuning) for engine in ENGINE_GROUPS)
        print(json.dumps(dict(development=tuning, selected=winners), indent=2), flush=True)
        candidates = tuple(dict.fromkeys(("tesseract-6", *winners)))
        results = list(pool.map(partial(evaluate_capture, methods=candidates, rapid_python=rapid_python),
                                [(reserved, row, profile) for row in test for profile in PROFILES]))
    summaries = summarize_methods(results, candidates)

    def passes_quality(method):
        profiles = summaries[method]
        return profiles["degraded"]["suggestions"]["gains"] >= 8 and all(
            not (p["suggestions"]["new_errors"] or p["suggestions"]["lost_grounded"]
                 or p["suggestions"]["changed_existing"])
            for p in profiles.values()
        )

    def passes_stage(method):
        profiles = summaries[method]
        return any(p["eligible_stage"]["attempts"] for p in profiles.values()) and all(
            p["eligible_stage"]["attempts"] == p["eligible_stage"]["statuses"].get("ok", 0)
            for p in profiles.values()
        )

    return dict(revision=REVISION, checksum=TRAIN_SHA256, selected=winners, development=tuning, reserved=summaries,
                development_ids=[row["id"] for row in chosen],
                reserved_documents=[{key: row[key] for key in ("id", "layout", "sha256")} for row in test],
                passes_quality={name: passes_quality(name) for name in candidates},
                passes_isolated_stage={name: passes_stage(name) for name in candidates})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--reserved", required=True, type=Path)
    parser.add_argument("--rapid-python", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    report = run(args.development, args.reserved, args.rapid_python, args.jobs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
