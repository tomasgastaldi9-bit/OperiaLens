"""Compare DANFE latency and exact review decisions across two git revisions."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from math import ceil
from pathlib import Path

from operia.number_brazil_external_benchmark import MANIFEST, assess, load
from operia.number_brazil_worker_benchmark import ROOT, request, server

REPORTS = ROOT / "reports/ml_v4"


def datasets(root):
    return {
        "moc_first": load(root, REPORTS / "invoice_number_danfe_moc_jpeg_manifest.json"),
        "moc_second": load(root, REPORTS / "invoice_number_danfe_moc_jpeg_second_manifest.json"),
        "regression": load(root / "brazil-external", MANIFEST),
        "erp": load(root / "danfe-vertical", REPORTS / "invoice_number_danfe_header_manifest.json"),
    }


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
    cases = datasets(root)
    reports = {}
    for name in selected:
        tasks = cases[name]
        data = []
        repetitions = rounds if name.startswith("moc_") else 1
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--groups", nargs="+", choices=("moc_first", "moc_second", "regression", "erp"),
                        default=("moc_first", "moc_second", "regression", "erp"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.root, args.before.resolve(), args.rounds, args.groups), indent=2) + "\n")
