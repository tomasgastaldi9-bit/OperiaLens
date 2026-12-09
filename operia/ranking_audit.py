"""Audit within-field ranking and amount associations on the frozen pilot."""
import gzip
import json
import subprocess
from collections import defaultdict, Counter
from pathlib import Path

from operia.dataset import FIELDS, write_json
from operia.features import load_tables
from operia.logistic_metrics import group_candidates, safe
from operia.pilot import overlap

BASE = "782674fc8b34371ce0d299242d25ff9bb38f2cde"
OUT = Path("reports/session06b")
MONEY = ("subtotal", "tax", "total")


def frozen(path):
    return subprocess.check_output(["git", "show", f"{BASE}:{path}"])


def ranking_metrics(table, ranking):
    totals = defaultdict(Counter)
    positive = {(r["image_id"], r["field"]) for r, y in zip(table["metadata"], table["y"], strict=True) if y == 1}
    for doc in table["documents"]:
        for field in FIELDS:
            truth = doc["values"][field]
            if truth is None:
                continue
            key = doc["id"], field
            candidates = ranking.get(key, [])
            rank = next((i for i, (_, index, _) in enumerate(candidates, 1) if table["y"][index] == 1), None)
            value_rank = next((i for i, (_, _, value) in enumerate(candidates, 1) if truth == value), None)
            for group in ("overall", f"field/{field}", f"profile/{doc['profile']}"):
                totals[group].update(expected=1, reachable=key in positive, top1=rank == 1,
                                     top3=rank is not None and rank <= 3, reciprocal=1/rank if rank else 0,
                                     value_top1=value_rank == 1,
                                     value_top3=value_rank is not None and value_rank <= 3)
    return {k: {**c, "candidate_recall": safe(c["reachable"], c["expected"]),
                "top1_accuracy": safe(c["top1"], c["expected"]), "top3_accuracy": safe(c["top3"], c["expected"]),
                "mrr": safe(c["reciprocal"], c["expected"]),
                "top1_given_positive": safe(c["top1"], c["reachable"]),
                "top3_given_positive": safe(c["top3"], c["reachable"]),
                "mrr_given_positive": safe(c["reciprocal"], c["reachable"]),
                "value_top1_accuracy": safe(c["value_top1"], c["expected"]),
                "value_top3_accuracy": safe(c["value_top3"], c["expected"])} for k, c in totals.items()}


def amount_confusions(table, predictions):
    documents = {d["id"]: d for d in table["documents"]}
    counts, examples = defaultdict(Counter), defaultdict(list)
    for row in predictions:
        field = row["field"]
        if field not in MONEY:
            continue
        value, box = row["value"], row["box"]
        if value is None:
            source = "abstain"
        else:
            matches = sorted({e["field"] for e in documents[row["image_id"]]["evidence"]
                              if e["field"] in MONEY and e["value"] == value and overlap(box, e["box"])})
            source = "+".join(matches) if matches else "unattributed"
        counts[field][source] += 1
        if source not in (field, "abstain") and len(examples[field]) < 8:
            examples[field].append({**row, "observed_source": source})
    return dict(matrix=counts, examples=examples)


def run():
    tables = load_tables()
    archive = json.loads(gzip.decompress(frozen("reports/session06/validation_predictions.json.gz")))
    config = json.loads(frozen("reports/session06/model.json"))
    oof = json.loads(gzip.decompress(frozen("reports/session06/oof_predictions.json.gz")))
    write_json(OUT / "historical_audit.json", dict(
        source=BASE, training_rank=ranking_metrics(tables["train"], group_candidates(
            tables["train"]["metadata"], oof[config["config"]["name"]])),
        diagnostic_validation_rank=ranking_metrics(tables["validation"], group_candidates(
            tables["validation"]["metadata"], archive["candidate_scores"])),
        monetary_confusions={method: amount_confusions(tables["validation"], archive[method])
                             for method in ("logistic", "deterministic")},
        strongest_coefficients=sorted(zip(config["columns"], config["coefficients"]),
                                      key=lambda p: -abs(p[1]))[:16]))


if __name__ == "__main__":
    run()
