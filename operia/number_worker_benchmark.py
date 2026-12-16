"""Measure cold isolated Paddle and frozen invoice-number quality on FATURA2."""
import argparse
import json
import os
import signal
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from operia.external_header_benchmark import REVISION, TRAIN_SHA256, inside_region
from operia.ml_v4_number_external import PROFILES
from operia.number_column_benchmark import compare, metrics
from operia.number_cross_engine_benchmark import PADDLE, manifest
from operia.number_paddle_locator_benchmark import WORKER
from operia.number_word_benchmark import MAX_DET_SIDE, prepare, read_headers

ADDRESS_MIB = 1536
CPU_LIMIT = (20, 22)
WALL_SECONDS = 25


def failure(code, stderr):
    if code == -signal.SIGXCPU:
        return "cpu_limit"
    if any(marker in stderr for marker in (b"ResourceExhaustedError", b"MemoryError", b"Cannot allocate memory")):
        return "allocation_failure"
    return "process_failure"


def bounded(task):
    folder, job = task
    request = folder / f"{job['id']}.request.json"
    response = folder / f"{job['id']}.response.json"
    request.write_text(json.dumps([job]))
    command = [str(PADDLE), str(WORKER), str(request), str(response), "--max-det-side", str(MAX_DET_SIDE)]
    status, elapsed, _ = run_limited(command)
    reading = None
    if status == "ok":
        try:
            reading, = json.loads(response.read_text())["rows"]
            if reading["id"] != job["id"]:
                raise ValueError("Unexpected capture ID")
        except (OSError, ValueError, KeyError):
            reading = None
            status = "invalid_response"
    return dict(id=job["id"], profile=job["profile"], status=status, wall_ms=elapsed), reading


def run_limited(command, *, wall_seconds=WALL_SECONDS):
    address = ADDRESS_MIB * 1024**2
    limits = ["prlimit", f"--as={address}:{address}", f"--cpu={CPU_LIMIT[0]}:{CPU_LIMIT[1]}", "--"]
    start = perf_counter()
    with subprocess.Popen(limits + command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          start_new_session=True) as process:
        try:
            output, stderr = process.communicate(timeout=max(0, wall_seconds - (perf_counter() - start)))
            status = "ok" if process.returncode == 0 else failure(process.returncode, stderr)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            output = b""
            status = "wall_limit"
    elapsed = (perf_counter() - start) * 1000
    return status, elapsed, output


def summarize_runtime(records):
    def p95(values):
        return sorted(values)[ceil(.95 * len(values))-1] if values else None

    return dict(attempts=len(records), statuses=dict(Counter(row["status"] for row in records)),
                wall_ms_p95=p95([r["wall_ms"] for r in records]),
                successful_wall_ms_p95=p95([r["wall_ms"] for r in records if r["status"] == "ok"]))


def judge(pool, directory, fixtures, prepared, readings):
    return list(pool.map(partial(compare, grounded=inside_region), [
        (directory, fixtures[row["id"]], row, readings.get(job["id"]) if job else None)
        for row, job in prepared
    ]))


def run(directory, jobs):
    source = manifest(directory)
    fixtures = {row["id"]: row for row in source["documents"]}
    if source["revision"] != REVISION or source["checksum"] != TRAIN_SHA256 or len(fixtures) != 40:
        raise ValueError("Unexpected FATURA2 cohort")
    if set(Counter(row["layout"] for row in fixtures.values()).values()) != {8}:
        raise ValueError("Expected five groups of eight invoices")
    if len({row["sha256"] for row in fixtures.values()}) != 40:
        raise ValueError("Repeated FATURA2 images")
    with TemporaryDirectory() as path, ProcessPoolExecutor(max_workers=jobs) as pool:
        folder = Path(path)
        tasks = [(directory, fixture, profile, folder) for fixture in fixtures.values() for profile in PROFILES]
        prepared = list(pool.map(partial(prepare, grounded=inside_region, cohort="fatura2"), tasks))
        pending = [job for _, job in prepared if job]
        print(f"Prepared {len(pending)} eligible headers", flush=True)
        start = perf_counter()
        readings, runtimes = read_headers(folder, pending) if pending else ({}, [])
        batch_ms = (perf_counter() - start) * 1000
        if readings.keys() != {job["id"] for job in pending}:
            raise ValueError("Unexpected unconstrained OCR response")
        unrestricted = judge(pool, directory, fixtures, prepared, readings)
        print("Unrestricted comparison complete", flush=True)
        runtime = []
        bounded_readings = {}
        with ThreadPoolExecutor(max_workers=2) as workers:
            for result, reading in workers.map(bounded, [(folder, job) for job in pending]):
                runtime.append(result)
                if reading:
                    bounded_readings[result["id"]] = reading
                print(result["id"], result["status"], round(result["wall_ms"]), flush=True)
        constrained = judge(pool, directory, fixtures, prepared, bounded_readings)

    profiles = {}
    for profile in PROFILES:
        reference, trial = [[row for row in group if row[0]["profile"] == profile]
                            for group in (unrestricted, constrained)]
        record = [row for row in runtime if row["profile"] == profile]
        profiles[profile] = dict(
            unrestricted=metrics(reference), limited=metrics(trial), runtime=summarize_runtime(record),
            lost_unrestricted_legacy=sum(old[0]["header"]["grounded"] and not new[1]["header"]["grounded"]
                                         for old, new in zip(reference, trial, strict=True)),
            by_template={
                template: metrics([row for row in reference if fixtures[row[0]["id"]]["layout"] == template])
                for template in sorted({row["layout"] for row in fixtures.values()})
            },
        )

    def passes_quality(mode):
        return profiles["degraded"][mode]["new_grounded"] >= 8 and all(
            not (p[mode]["new_errors"] or p[mode]["lost_grounded"] or p[mode]["trial"]["changed_existing"]
                 or (mode == "limited" and p["lost_unrestricted_legacy"]))
            for p in profiles.values()
        )

    return dict(
        revision=REVISION, source_sha256=TRAIN_SHA256,
        documents=[{key: row[key] for key in ("id", "layout", "sha256")} for row in fixtures.values()],
        limits=dict(address_mib=ADDRESS_MIB, cpu_soft_seconds=CPU_LIMIT[0],
                    cpu_hard_seconds=CPU_LIMIT[1], wall_seconds=WALL_SECONDS, max_det_side=MAX_DET_SIDE),
        profiles=profiles, bounded_runs=runtime,
        unlimited_paddle=dict(workers=runtimes, batch_ms=batch_ms),
        passes_unrestricted_quality=passes_quality("unrestricted"),
        passes_limited_quality=passes_quality("limited"),
        passes_paddle_runtime=bool(runtime) and all(r["status"] == "ok" and r["wall_ms"] <= WALL_SECONDS * 1000
                                                 for r in runtime),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    report = run(args.directory, args.jobs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
