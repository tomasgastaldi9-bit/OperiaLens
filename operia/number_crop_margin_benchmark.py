"""Audit invoice crop bounds and compare fixed horizontal margins."""
import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from operia.dataset import SIZE
from operia.date_reread import crop_bounds, date_crop
from operia.invoice_io import image_page
from operia.ml_v4_candidates import crop_value, read_crop
from operia.ml_v4_number_external import PROFILES, load_capture
from operia.number_cross_engine_benchmark import PADDLE, manifest
from operia.number_header_benchmark import summarize
from operia.number_header_reread import locate_header_number, project_header_tokens
from operia.number_paddle_locator_benchmark import WORKER, prepare, score

MARGINS = (.15, .40, .70)


def reference_fraction(bounds, region, size):
    if bounds is None:
        return 0.0
    x0, y0, x1, y1 = (
        value * pixels / canonical
        for value, pixels, canonical in zip(region, size * 2, SIZE * 2, strict=True)
    )
    left, top, right, bottom = bounds
    area = (x1-x0) * (y1-y0)
    if area <= 0:
        return 0.0
    return max(0, min(right, x1)-max(left, x0)) * max(0, min(bottom, y1)-max(top, y0)) / area


def evaluate_margins(task, *, margins, audit):
    directory, fixture, base, reading = task
    detected = None
    crop_results = {}
    reference = None
    raster = None
    if reading is not None:
        data, reference = load_capture(directory, fixture, base["profile"])
        raster = image_page(data)
        tokens = project_header_tokens(reading["tokens"], raster)
        detected = locate_header_number(raster, read_header=lambda _: tokens)

    rows = {}
    for margin in margins:
        start = perf_counter()
        accepted = None
        status = "no_header_candidate" if reading else base["status"]
        if detected is not None:
            bounds = crop_bounds(raster.size, detected["box"], horizontal_margin=margin)
            crop = date_crop(raster, detected["box"], horizontal_margin=margin)
            status = "invalid_crop"
            if crop is not None:
                raw = read_crop(crop)["text"].strip()
                value = crop_value("invoice_number", raw)
                accepted = detected if value == detected["value"] else None
                status = "confirmed" if accepted else "unconfirmed_header_read"
                if audit is not None:
                    case = f"{base['id']}-{base['profile']}-{margin:.2f}"
                    crop.save(audit / f"{case}.png")
                    crop_results[str(margin)] = dict(
                        expected=fixture["expected"], candidate=detected["value"], raw=raw, parsed=value,
                        localized=score(detected, fixture, reference)["grounded"],
                        reference_fraction=reference_fraction(bounds, reference, raster.size),
                        file=f"{case}.png",
                    )
        rows[str(margin)] = dict(
            base, header=score(accepted, fixture, reference) if accepted else base["agreement"],
            header_added=accepted is not None, status=status,
            header_ms=reading["latency_ms"] + (perf_counter()-start)*1000 if reading else None,
        )
    return rows, crop_results


def choose_margin(metrics):
    baseline = metrics[str(MARGINS[0])]["gains"]
    viable = [
        margin for margin in MARGINS[1:] if metrics[str(margin)]["new_errors"] == 0
        and metrics[str(margin)]["gains"] > baseline
    ]
    return max(viable, key=lambda margin: (metrics[str(margin)]["gains"], -margin), default=MARGINS[0])


def verify_cohorts(previous, development, holdout):
    cohorts = [*previous, development, holdout]
    if [len(m["documents"]) for m in cohorts] != [60, 40, 40, 40, 20]:
        raise ValueError("Unexpected cohort sizes")
    if len({m["checksum"] for m in cohorts}) != 1:
        raise ValueError("Cohorts must use the same dataset")
    rows = [doc for m in cohorts for doc in m["documents"]]
    if any(len({doc[key] for doc in rows}) != len(rows) for key in ("id", "sha256")):
        raise ValueError("Invoice IDs or raster hashes overlap")


def run(directory, profiles, margins, jobs, audit):
    fixtures = manifest(directory)
    by_id = {f["id"]: f for f in fixtures["documents"]}
    with TemporaryDirectory() as temporary:
        crops = Path(temporary)
        tasks = [(directory, fixture, profile, crops) for fixture in by_id.values() for profile in profiles]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            prepared = list(pool.map(prepare, tasks))
            pending = [job for _, job, _ in prepared if job]
            request, response = crops / "request.json", crops / "response.json"
            request.write_text(json.dumps(pending))
            subprocess.run([str(PADDLE), str(WORKER), str(request), str(response)], check=True, timeout=420)
            output = json.loads(response.read_text())
            readings = {r["id"]: r for r in output.pop("rows")}
            if readings.keys() != {job["id"] for job in pending}:
                raise ValueError("Paddle result set differs from eligible pages")
            cases = list(pool.map(partial(evaluate_margins, margins=margins, audit=audit), [
                (directory, by_id[row["id"]], row, readings[job["id"]] if job else None)
                for row, job, _ in prepared
            ]))
    by_profile = {}
    for profile in profiles:
        pairs = [(row, job, case) for (row, job, _), case in zip(prepared, cases, strict=True)
                 if row["profile"] == profile]
        timings = [readings[job["id"]]["latency_ms"] for _, job, _ in pairs if job]
        by_profile[profile] = dict(
            margins={str(m): summarize([case[0][str(m)] for _, _, case in pairs]) for m in margins},
            paddle_ocr_ms_median=median(timings) if timings else None,
        )
    if audit is not None:
        (audit / "readings.json").write_text(json.dumps([
            dict(id=row["id"], margins=case[1]) for (row, _, _), case in zip(prepared, cases, strict=True)
            if case[1]
        ], indent=2) + "\n")
    return dict(ids=list(by_id), source_sha256=fixtures["checksum"], paddle_runtime=output, profiles=by_profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--previous", type=Path, nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    development, holdout = manifest(args.development), manifest(args.holdout)
    verify_cohorts([manifest(x) for x in args.previous], development, holdout)
    if args.selection:
        selection = json.loads(args.selection.read_text())
        if selection["ids"] != [r["id"] for r in development["documents"]] or selection["source_sha256"] != development["checksum"]:
            raise ValueError("Development selection does not match the frozen cohort")
        selected = choose_margin(selection["profiles"]["degraded"]["margins"])
        if selected != selection["selected_margin"]:
            raise ValueError("Development selection does not match the fixed policy")
        report = run(args.holdout, PROFILES, tuple(sorted({MARGINS[0], selected})), args.jobs, None)
        outcomes = [r["margins"][str(selected)] for r in report["profiles"].values()]
        report["meets_quality_criterion"] = (
            report["profiles"]["degraded"]["margins"][str(selected)]["gains"] >= 8 and
            all(not (r["new_errors"] or r["lost_grounded"] or r["changed_existing"]) for r in outcomes)
        )
    else:
        if args.audit:
            args.audit.mkdir(parents=True, exist_ok=True)
        report = run(args.development, ("degraded",), MARGINS, args.jobs, args.audit)
        selected = choose_margin(report["profiles"]["degraded"]["margins"])
    report["selected_margin"] = selected
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
