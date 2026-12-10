"""Matched manual-only control under the archived LayoutLM combined protocol."""
import gzip
import json
import subprocess
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from operia.advanced_features import load_advanced
from operia.dataset import write_json
from operia.features import load_tables, packed_json
from operia.layoutlm_experiment import GRID, manual_matrices
from operia.logistic_metrics import DocumentEvaluation, candidate_metrics, group_candidates
from operia.model_protocol import grouped_folds
from operia.ranking_audit import ranking_metrics
from operia.ranking_experiment import policy_table, rule_choices
from operia.train_logistic import fit_model, partition

BASE = "3a5dccaf51f0701769ff64beb751a582e20f9f7d"
OUT = Path("reports/session09b")


def historical(file, compressed=False):
    raw = subprocess.check_output(["git", "show", f"{BASE}:reports/session09/{file}"])
    return json.loads(gzip.decompress(raw) if compressed else raw)


def report(table, scores, policy):
    ranking = group_candidates(table["metadata"], scores)
    document, predictions = DocumentEvaluation(table).evaluate(ranking, policy["threshold"], policy["margin"], details=True)
    return dict(document=document, ranking=ranking_metrics(table, ranking),
                candidate=candidate_metrics(np.asarray(table["y"]), scores)), predictions


def selection(run):
    return run["policy"]["value_f1"], run["policy"]["evidence_f1"], -run["c"]


def run():
    tables = load_tables()
    train, val = tables["train"], tables["validation"]
    geometry = load_advanced(tables)
    previous = historical("training_grid.json")
    previous_scores = historical("oof_scores.json.gz", True)
    scores = {c: np.full(len(train["y"]), np.nan) for c in GRID}
    records = {c: dict(c=c, folds=[]) for c in GRID}
    with threadpool_limits(limits=1):
        for fold, (fi, hi) in enumerate(grouped_folds(train["documents"], 5, seed=6)):
            ff = {train["documents"][i]["family"] for i in fi}
            hf = {train["documents"][i]["family"] for i in hi}
            fit, ix = partition(train, ff)
            held, hx = partition(train, hf)
            xf, xh, _ = manual_matrices(fit, held, geometry["train"][ix], geometry["train"][hx])
            for c in GRID:
                ref = next(r for r in previous["records"] if r["mode"] == "combined" and r["c"] == c)["folds"][fold]
                assert ref["fit_families"] == sorted(ff) and ref["held_families"] == sorted(hf)
                model, stats = fit_model(xf, np.asarray(fit["y"]), c, False)
                scores[c][hx] = model.predict_proba(xh)[:, 1]
                records[c]["folds"].append(dict(fold=fold, held_families=sorted(hf), features=xf.shape[1],
                    **{k:stats[k] for k in ("steps","converged","train_seconds")}))
        for c in GRID:
            assert np.isfinite(scores[c]).all()
            ranking = group_candidates(train["metadata"], scores[c])
            policy, trials = policy_table(ranking, train)
            fallback, fallback_trials = policy_table(ranking, train, rule_choices(train))
            records[c].update(policy=policy, trials=trials, fallback=fallback, fallback_trials=fallback_trials,
                              candidate=candidate_metrics(np.asarray(train["y"]), scores[c]))
        winner = max(records.values(), key=selection)
        c = winner["c"]
        archived = previous["selected"]["combined"]
        models = {"manual": (scores[c], winner["policy"]),
                  "combined": (np.asarray(previous_scores[f"combined:{archived['c']}"]), archived["policy"])}
        per_family = []
        for family in range(18):
            subset, idx = partition(train, {family})
            row = dict(family=family, pages=len(subset["documents"]))
            for method, (probabilities, policy) in models.items():
                result, _ = report(subset, probabilities[idx], policy)
                row[method] = dict(macro_f1=result["document"]["macro_value_f1"],
                    evidence=result["document"]["overall"]["evidence_tp"], ap=result["candidate"]["average_precision"])
            per_family.append(row)
        xf, xv, transform = manual_matrices(train, val, geometry["train"], geometry["validation"])
        model, stats = fit_model(xf, np.asarray(train["y"]), c, False)
        diagnostic = model.predict_proba(xv)[:, 1]
    validation, predictions = report(val, diagnostic, winner["policy"])
    paired = []
    for c in GRID:
        ref = next(r for r in previous["records"] if r["mode"] == "combined" and r["c"] == c)
        paired.append(dict(c=c, manual_f1=records[c]["policy"]["value_f1"], combined_f1=ref["policy"]["value_f1"],
                           manual_ap=records[c]["candidate"]["average_precision"], combined_ap=ref["candidate"]["average_precision"]))
    write_json(OUT/"manual_control.json", dict(source=BASE, grid=list(records.values()), selected=winner["c"],
          paired_oof=paired, per_family=per_family, diagnostic=validation, final_fit=stats,
          transform=transform))
    packed_json(OUT/"manual_scores.json.gz", dict(oof={str(c):s.tolist() for c,s in scores.items()},
                                                diagnostic=diagnostic.tolist(), fields=predictions))


if __name__ == "__main__":
    run()
