"""Pair the normal and opt-in OCR workers on frozen, annotated cohorts."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from fastapi.testclient import TestClient

from operia.external_header_benchmark import REVISION as FATURA_REVISION, TRAIN_SHA256, inside_region
from operia.invoice_local_recapture_benchmark import check_reserved, variants
from operia.invoice_recapture_recheck import check_fatura
from operia.ledgerlens_number_cohort import REVISION, SHA256
from operia.ml_v4_number_external import load_capture
from operia.number_edge_photo_benchmark import photo_variants
from operia.number_worker_benchmark import summarize_runtime
from operia.pilot import overlap
from operia.serving.api import create_app

TOKEN = "invoice-pilot-local-synthetic-token"
MIN_ORIGINAL_GAINS = 8


def captures(directory, fixtures, source):
    for fixture in fixtures:
        data, region = load_capture(directory, fixture, "rendered")
        if source == "ledger":
            items = ((name, blob, box, clipped) for name, blob, box, clipped
                     in photo_variants(data, fixture["region"], region)
                     if name in ("original", "photo-right-74"))
        else:
            items = ((name, blob, box, name == "crop-right" and fixture["region"][2] > round(.72 * fixture["width"]))
                     for name, blob, box in variants(data, fixture["region"]) if name in ("original", "crop-right"))
        for name, blob, box, clipped in items:
            yield (fixture["id"], name), blob, box, clipped, fixture["expected"]


def run_request(task, *, client):
    _, blob, _, _, _ = task
    start = perf_counter()
    response = client.post("/v1/extract?route=ocr", content=blob, headers={
        "Authorization": f"Bearer {TOKEN}", "Content-Type": "application/octet-stream",
    })
    runtime = {"status": "ok" if response.status_code == 200 else str(response.status_code),
               "wall_ms": (perf_counter() - start)*1000}
    if response.status_code != 200:
        return runtime, None
    return runtime, response.json()["fields"]


def run_workers(tasks, enabled):
    with patch.dict("os.environ", {
        "OPERIA_API_TOKEN": TOKEN, "OPERIA_WORKERS": "2", "OPERIA_SHADOW": "0",
        "OPERIA_REVIEW_NUMBER_LABEL": "1", "OPERIA_REVIEW_NUMBER_HEADER": str(int(enabled)),
        "OPERIA_REVIEW_NUMBER_AGREEMENT": "0", "OPERIA_REVIEW_DATE_REREAD": "0",
    }), TestClient(create_app()) as client, ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(partial(run_request, client=client), tasks))


def compare(tasks, baseline, trial, grounded):
    summary = dict(documents=len(tasks), gains=0, wrong_new=0, on_clipped=0, changed_existing=0,
                   changed_other_fields=0, eligible=0, new_suggestions=0)
    for (_, _, reference, clipped, expected), (_, old), (_, new) in zip(tasks, baseline, trial, strict=True):
        if old is None or new is None:
            continue
        before, after = old["invoice_number"], new["invoice_number"]
        summary["changed_other_fields"] += any(old[key] != new[key] for key in old if key != "invoice_number")
        if before["value"] is not None:
            summary["changed_existing"] += before != after
            continue
        summary["eligible"] += before["abstention_reason"] == "invoice_number_label_found"
        if after["value"] is None:
            continue
        summary["new_suggestions"] += 1
        summary["on_clipped"] += clipped
        correct = after["value"] == expected and reference is not None and grounded(after["evidence_box"], reference)
        summary["gains"] += correct
        summary["wrong_new"] += not correct
    for name, records in (("baseline_runtime", baseline), ("trial_runtime", trial)):
        summary[name] = dict(summarize_runtime([item for item, _ in records]),
                             timeout_count=sum(item["wall_ms"] > 25000 for item, _ in records))
    return summary


def benchmark(directory, fixtures, source):
    # FATURA2 is JPEG with pixel-space row annotations; width decides geometric clipping.
    if source == "fatura":
        from PIL import Image

        for row in fixtures:
            with Image.open(directory / row["file"]) as image:
                row["width"] = image.width
    tasks = list(captures(directory, fixtures, source))
    baseline = run_workers(tasks, False)
    trial = run_workers(tasks, True)
    outcomes = {}
    for profile in dict.fromkeys(task[0][1] for task in tasks):
        indexes = [i for i, task in enumerate(tasks) if task[0][1] == profile]
        outcomes[profile] = compare([tasks[i] for i in indexes], [baseline[i] for i in indexes],
                                    [trial[i] for i in indexes], overlap if source == "ledger" else inside_region)
    return outcomes


def regression_failures(profiles, *, min_original_gains=MIN_ORIGINAL_GAINS):
    failures = []
    for profile, row in profiles.items():
        for key in ("wrong_new", "on_clipped", "changed_existing", "changed_other_fields"):
            if row[key]:
                failures.append(f"{profile}: {key}={row[key]}")
        for mode in ("baseline_runtime", "trial_runtime"):
            runtime = row[mode]
            if runtime["statuses"] != {"ok": row["documents"]} or runtime["timeout_count"]:
                failures.append(f"{profile}: {mode} did not complete all requests within 25 seconds")
    if profiles.get("original", {}).get("gains", 0) < min_original_gains:
        failures.append(f"original: expected at least {min_original_gains} new grounded invoice numbers")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--source", choices=("ledger", "fatura"), required=True)
    parser.add_argument("--previous", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help="Exit with an error if the pilot quality gates fail")
    args = parser.parse_args()
    if args.source == "ledger":
        fixtures = check_reserved(args.directory, args.previous)
        revision, checksum = REVISION, SHA256
    else:
        fixtures = check_fatura(args.directory, args.previous)
        revision, checksum = FATURA_REVISION, TRAIN_SHA256
    report = benchmark(args.directory, fixtures, args.source)
    failures = regression_failures(report)
    args.output.write_text(json.dumps(dict(source=args.source, revision=revision, checksum=checksum,
                                          documents=[{k: doc[k] for k in ("id", "sha256", "layout")} for doc in fixtures],
                                          profiles=report, regression_failures=failures), indent=2) + "\n")
    if args.check and failures:
        raise SystemExit("\n".join(failures))
