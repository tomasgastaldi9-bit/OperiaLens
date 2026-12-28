"""Compare DANFE latency and exact review decisions across two git revisions."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from math import ceil
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from PIL import Image

from operia.number_brazil_external_benchmark import MANIFEST, assess, load
from operia.number_brazil_worker_benchmark import ROOT, request, server

REPORTS = ROOT / "reports/ml_v4"


def load_group(root, name):
    source, manifest = {
        "moc_first": (root, REPORTS / "invoice_number_danfe_moc_jpeg_manifest.json"),
        "moc_second": (root, REPORTS / "invoice_number_danfe_moc_jpeg_second_manifest.json"),
        "regression": (root / "brazil-external", MANIFEST),
        "goods_tilt": (root / "brazil-external", MANIFEST),
        "service_regression": (root / "brazil-external", MANIFEST),
        "service_holdout": (root / "brazil-external", REPORTS / "invoice_number_danfse_latency_manifest.json"),
        "service_transfer": (root, REPORTS / "invoice_number_danfse_wide_transfer_manifest.json"),
        "erp": (root / "danfe-vertical", REPORTS / "invoice_number_danfe_header_manifest.json"),
    }[name]
    tasks = load(source, manifest, angles=(-3, 3)) if name in ("service_transfer", "goods_tilt") else load(source, manifest)
    if name == "goods_tilt":
        return [task for task in tasks if task[1]["kind"] == "danfe" and task[1]["profile"].startswith("jpeg_tilt")]
    return [task for task in tasks if task[1]["kind"] == "danfse"] if name == "service_regression" else tasks


def replay(repository, tasks):
    with server(True, jpeg_confirmation=True, root=repository) as client, ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(partial(request, client=client), tasks))
        metrics = client.get("/metrics")
        metrics.raise_for_status()
        return results, metrics.json()


def compare(tasks, before, after):
    rows = []
    for (content, truth), original, candidate in zip(tasks, before, after, strict=True):
        old_fields, new_fields = original["fields"], candidate["fields"]
        both = old_fields is not None and new_fields is not None
        same_number = both and old_fields["invoice_number"]["value"] == new_fields["invoice_number"]["value"]
        same_box = both and old_fields["invoice_number"]["evidence_box"] == new_fields["invoice_number"]["evidence_box"]
        same_other = both and all(old_fields[field] == new_fields[field] for field in old_fields if field != "invoice_number")
        rows.append(dict(id=truth["id"], profile=truth["profile"], sha256=hashlib.sha256(content).hexdigest(),
                         before=assess(original, truth), after=assess(candidate, truth),
                         same_number=same_number, same_box=same_box, same_other_fields=same_other))
    return rows


def summarize(rows, mode):
    times = sorted(row[mode]["wall_ms"] for row in rows)
    outcomes = [row[mode] for row in rows]
    return dict(requests=len(rows), p95_ms=times[ceil(.95 * len(times)) - 1],
                failed=sum(row["status"] != 200 for row in outcomes),
                correct=sum(row["outcome"] == "correct_number" for row in outcomes),
                correct_blanks=sum(row["outcome"] == "correct_blank" for row in outcomes),
                incorrect=sum(row["outcome"] == "incorrect_suggestion" for row in outcomes),
                access_keys=sum(row["access_key"] for row in outcomes),
                number_copies=sum(row["number_copy"] for row in outcomes))


def run(root, previous, rounds, selected):
    reports = {}
    for name in selected:
        tasks = load_group(root, name)
        data = []
        repetitions = rounds if name.startswith(("moc_", "service_")) else 1
        for round_index in range(repetitions):
            order = (("before", previous), ("after", ROOT))
            if round_index % 2:
                order = order[::-1]
            runs = {stage: replay(repository, tasks) for stage, repository in order}
            rows = compare(tasks, runs["before"][0], runs["after"][0])
            data.append(dict(rows=rows, metrics={stage: result[1] for stage, result in runs.items()},
                             before=summarize(rows, "before"), after=summarize(rows, "after")))
        combined = [row for repetition in data for row in repetition["rows"]]
        reports[name] = dict(rounds=data, before=summarize(combined, "before"), after=summarize(combined, "after"))
    return reports


def profile(root, selected):
    from operia import number_brazil_locator, number_header_review
    from operia.invoice_inference import artifacts, inference

    artifacts("logistic")
    rows = []
    for group in selected:
        for content, truth in load_group(root, group):
            calls = []
            seen = set()

            def timed(stage, original):
                def recognize(path, *, psm, **kwargs):
                    key = (psm, hashlib.sha256(path.read_bytes()).hexdigest())
                    duplicate = key in seen
                    seen.add(key)
                    with Image.open(path) as image:
                        width, height = image.size
                    start = perf_counter()
                    try:
                        return original(path, psm=psm, **kwargs)
                    finally:
                        calls.append(dict(stage=stage, psm=psm, ms=round((perf_counter() - start) * 1000, 2),
                                          duplicate=duplicate, width=width, height=height))
                return recognize

            primary = patch.object(number_brazil_locator, "recognize", timed("brazil", number_brazil_locator.recognize))
            generic = patch.object(number_header_review, "recognize", timed("generic_header", number_header_review.recognize))
            with primary, generic:
                extraction = inference(content, mode="ocr", inspect_text=False, number_label_review=True,
                                       number_header_review=True, number_brazil_review=True)
            rows.append(dict(id=truth["id"], profile=truth["profile"], route_ms=extraction["route_ms"],
                             ocr_ms=extraction["ocr_ms"], primary_ms=extraction["primary_latency_ms"],
                             returned_number=extraction["fields"]["invoice_number"]["value"] is not None,
                             calls=calls))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--before", type=Path)
    mode.add_argument("--profile", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--groups", nargs="+",
                        choices=("moc_first", "moc_second", "regression", "goods_tilt", "erp",
                                 "service_regression", "service_holdout", "service_transfer"),
                        default=("moc_first", "moc_second"))
    args = parser.parse_args()
    report = (profile(args.root, args.groups) if args.profile
              else run(args.root, args.before.resolve(), args.rounds, args.groups))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
