"""Grouped ablations, ranking metrics and a rule-preserving fallback."""
import gzip
import itertools
import json
from collections import Counter
from dataclasses import asdict

import numpy as np
from threadpoolctl import threadpool_limits

from operia.advanced_features import COLUMNS, GROUPS, fit_numeric, load_advanced, transform_numeric
from operia.dataset import FIELDS, write_json
from operia.features import load_tables, packed_json
from operia.logistic_metrics import DocumentEvaluation, candidate_metrics, choose, group_candidates, safe
from operia.model_protocol import grouped_folds
from operia.ranking_audit import BASE, OUT, amount_confusions, frozen, ranking_metrics
from operia.train_logistic import fit_model, partition, prepare

VARIANTS = {
    "legacy_refit": (),
    "geometry": ("geometry",),
    "geometry_context": ("geometry", "context"),
    "improved": ("geometry", "context", "arithmetic"),
    "interactions_no_arithmetic": ("geometry", "context", "interactions"),
    "interactions": ("geometry", "context", "arithmetic", "interactions"),
}
GRID = tuple(itertools.product((.10, .20, .35, .50, .65, .80, .90, .95), (0., .05, .15)))


def design(groups, xf, xh, advanced_fit, advanced_held, yfit):
    columns = [column for group in groups for column in GROUPS[group]]
    idx = [COLUMNS.index(column) for column in columns]
    if not idx:
        return xf, xh, {}
    fitted = fit_numeric(advanced_fit[yfit >= 0][:, idx])
    return (np.column_stack((xf, transform_numeric(advanced_fit[:, idx], fitted))),
            np.column_stack((xh, transform_numeric(advanced_held[:, idx], fitted))),
            dict(columns=columns, medians=fitted[0].tolist(), means=fitted[1].tolist(), scales=fitted[2].tolist()))


def key_truth(table):
    return {(d["id"], field): d["values"][field] for d in table["documents"] for field in FIELDS}


def rule_choices(table):
    confidence = [r["mean_confidence"] for r in table["raw"]]
    ranking = group_candidates(table["metadata"], confidence, deterministic=True)
    return {key: options[0] for key, options in ranking.items() if len(options) == 1}


def policy_table(ranking, table, rules=None):
    truth = key_truth(table)
    expected = Counter(field for (_, field), value in truth.items() if value is not None)
    results = []
    labels = table["y"]
    if rules is not None:
        base_ok = sum(labels[c[1]] == 1 for c in rules.values())
        precision_floor = safe(base_ok, len(rules))
    for threshold, margin in GRID:
        predicted, value_tp, evidence_tp = Counter(), Counter(), Counter()
        for key, options in ranking.items():
            if rules is not None and key in rules:
                continue
            selected = choose(options, threshold, margin)
            if selected is None:
                continue
            _, i, value = selected
            field = key[1]
            predicted[field] += 1
            value_tp[field] += truth[key] == value
            evidence_tp[field] += labels[i] == 1
        count, correct = sum(predicted.values()), sum(evidence_tp.values())
        row = dict(threshold=threshold, margin=margin, predictions=count,
                   evidence_correct=correct, precision=safe(correct, count))
        if rules is None:
            for name, counter in (("value_f1", value_tp), ("evidence_f1", evidence_tp)):
                row[name] = float(np.mean([safe(2*counter[f], predicted[f]+expected[f]) for f in FIELDS]))
        else:
            row["precision_floor"] = precision_floor
            row["qualified"] = bool(count and row["precision"] >= precision_floor)
        results.append(row)
    if rules is None:
        return max(results, key=lambda r: (r["value_f1"], r["evidence_f1"])), results
    valid = [row for row in results if row["qualified"]]
    disabled = dict(threshold=2., margin=0., predictions=0, evidence_correct=0,
                    precision=0., precision_floor=precision_floor, qualified=False)
    return max(valid, key=lambda r: (r["evidence_correct"], r["precision"])) if valid else disabled, results


def choices(ranking, policy):
    return {key: entry for key, options in ranking.items()
            if (entry := choose(options, policy["threshold"], policy["margin"])) is not None}


def delta(answers, rules, labels):
    additional, removed = answers.keys() - rules.keys(), rules.keys() - answers.keys()
    changed = {key for key in answers.keys() & rules.keys() if answers[key][1] != rules[key][1]}
    return dict(additional=len(additional), additional_correct=sum(labels[answers[key][1]] == 1 for key in additional),
                additional_errors=sum(labels[answers[key][1]] != 1 for key in additional),
                removed=len(removed), changed=len(changed),
                corrected_changes=sum(labels[answers[k][1]] == 1 and labels[rules[k][1]] != 1 for k in changed),
                erroneous_changes=sum(labels[answers[k][1]] != 1 and labels[rules[k][1]] == 1 for k in changed))


def risk_curve(table, ranking, prefix=None):
    """Threshold-free diagnostic prefix curve. Rules, if supplied, are always kept."""
    prefix = prefix or {}
    labels = table["y"]
    truth = key_truth(table)
    expected = sum(value is not None for value in truth.values())
    total, correct = len(prefix), sum(labels[v[1]] == 1 for v in prefix.values())
    items = sorted((options[0] for key, options in ranking.items() if key not in prefix and options),
                   key=lambda option: (-option[0], option[1]))
    curve = []
    for index in range(len(items)+1):
        if index:
            total += 1
            correct += labels[items[index-1][1]] == 1
        curve.append(dict(accepted=total, evidence_correct=correct, coverage=total/len(truth),
                          risk=1-safe(correct, total) if total else 0.,
                          precision=safe(correct, total), recall=safe(correct, expected)))
    return curve


def match(curve, baseline):
    count = baseline["predicted"]
    floor = baseline["evidence"]["precision"]
    same = next((p for p in curve if p["accepted"] == count), None)
    qualified = [p for p in curve if p["accepted"] and p["precision"] >= floor]
    return dict(equal_coverage=same, recall_at_least_baseline_precision=max(
        qualified, key=lambda p: (p["recall"], p["precision"])) if qualified else None)


def train_oof(train, advanced):
    models = [(name, c) for name in VARIANTS for c in ((.1,) if name == "legacy_refit" else (.1, 1.))]
    probabilities = {(name, c): np.full(len(train["y"]), np.nan) for name, c in models}
    diagnostics = {key: [] for key in probabilities}
    folds = grouped_folds(train["documents"], folds=5, seed=6)
    for index, (fit_docs, held_docs) in enumerate(folds):
        ff = {train["documents"][i]["family"] for i in fit_docs}
        hf = {train["documents"][i]["family"] for i in held_docs}
        assert ff.isdisjoint(hf)
        fit, fi = partition(train, ff)
        held, hi = partition(train, hf)
        _, _, _, xf, xh = prepare(fit, held, True)
        y = np.asarray(fit["y"])
        for name, c in models:
            xfi, xhi, _ = design(VARIANTS[name], xf, xh, advanced[fi], advanced[hi], y)
            model, stats = fit_model(xfi, y, c, False)
            assert np.isnan(probabilities[name, c][hi]).all()
            probabilities[name, c][hi] = model.predict_proba(xhi)[:, 1]
            diagnostics[name, c].append(dict(fold=index, fit_families=sorted(ff), held_families=sorted(hf),
                                             held_documents=len(held["documents"]), **{k: stats[k] for k in
                                             ("steps", "converged", "train_seconds", "warnings")}))
    rules = rule_choices(train)
    runs = []
    for (name, c), scores in probabilities.items():
        assert np.isfinite(scores).all()
        ranking = group_candidates(train["metadata"], scores)
        policy, trials = policy_table(ranking, train)
        hybrid, fallback_trials = policy_table(ranking, train, rules)
        rank = ranking_metrics(train, ranking)
        runs.append(dict(name=name, c=c, policy=policy, trials=trials, hybrid=hybrid,
                         fallback_trials=fallback_trials, ranking=rank, folds=diagnostics[name, c],
                         candidate=candidate_metrics(np.asarray(train["y"]), scores)))
    packed_json(OUT / "oof_scores.json.gz", {f"{name}:{c}": scores.tolist() for (name,c), scores in probabilities.items()})
    return runs


def score_validation(train, val, advanced, runs):
    base = json.loads(gzip.decompress(frozen("reports/session06/validation_predictions.json.gz")))
    old_config = json.loads(frozen("reports/session06/model.json"))["config"]
    winners = {name: max((r for r in runs if r["name"] == name), key=lambda r: (
        r["policy"]["value_f1"], r["policy"]["evidence_f1"], -r["c"])) for name in VARIANTS}
    hybrid_winner = max((r for r in runs if r["name"] != "legacy_refit"),
                        key=lambda r: (r["hybrid"]["evidence_correct"], r["hybrid"]["precision"],
                                       r["policy"]["value_f1"]))
    write_json(OUT / "training_grid.json", dict(source=BASE, variants=VARIANTS, runs=runs,
        chosen={name: {"c": run["c"], "policy": run["policy"]} for name, run in winners.items()},
        hybrid=dict(name=hybrid_winner["name"], c=hybrid_winner["c"], policy=hybrid_winner["hybrid"])))
    transformer, names, mask, xf, xv = prepare(train, val, True)
    y = np.asarray(train["y"])
    scores = {"original_logistic": np.asarray(base["candidate_scores"])}
    policies = {"original_logistic": old_config["policy"]}
    artifacts = {}
    for name, r in winners.items():
        if name == "legacy_refit":
            continue
        policies[name] = r["policy"]
        xfi, xvi, stats = design(VARIANTS[name], xf, xv, advanced["train"], advanced["validation"], y)
        model, fit_stats = fit_model(xfi, y, r["c"], False)
        scores[name] = model.predict_proba(xvi)[:, 1]
        artifacts[name] = dict(c=r["c"], groups=VARIANTS[name], numeric=stats, **fit_stats)
    hname, hc, hp = hybrid_winner["name"], hybrid_winner["c"], hybrid_winner["hybrid"]
    if hc != winners[hname]["c"]:
        xfi, xvi, stats = design(VARIANTS[hname], xf, xv, advanced["train"], advanced["validation"], y)
        model, fit_stats = fit_model(xfi, y, hc, False)
        hybrid_scores = model.predict_proba(xvi)[:, 1]
        artifacts["hybrid_fallback"] = dict(c=hc, groups=VARIANTS[hname], numeric=stats, **fit_stats)
    else:
        hybrid_scores = scores[hname]
    write_json(OUT / "models.json", dict(legacy_columns=names, legacy_mask=mask.tolist(),
                                       legacy_transformer=asdict(transformer), fits=artifacts))
    ev = DocumentEvaluation(val)
    rules = rule_choices(val)
    report = {}
    all_predictions = {}
    report["rules"], all_predictions["rules"] = ev.evaluate(
        {key: [r] for key, r in rules.items()}, 0, 0, details=True)
    assert [(r["image_id"], r["field"], r["value"]) for r in all_predictions["rules"]] == [
        (r["image_id"], r["field"], r["value"]) for r in base["deterministic"]]
    rules_overall = report["rules"]["overall"]
    summary = {"rules": {"document": report["rules"]}}
    curves = {"rules": risk_curve(val, {key: [r] for key, r in rules.items()})}
    for name, values in scores.items():
        ranking = group_candidates(val["metadata"], values)
        p = policies[name]
        document, predictions = ev.evaluate(ranking, p["threshold"], p["margin"], details=True)
        curve = risk_curve(val, ranking)
        curves[name], all_predictions[name] = curve, predictions
        summary[name] = dict(document=document, ranking=ranking_metrics(val, ranking),
                             candidate=candidate_metrics(np.asarray(val["y"]), values),
                             matched=match(curve, rules_overall), changes=delta(choices(ranking, p), rules, val["y"]),
                             amount_confusions=amount_confusions(val, predictions))
    r = group_candidates(val["metadata"], hybrid_scores)
    combined = {**choices(r, hp), **rules}
    document, predictions = ev.evaluate({key: [v] for key, v in combined.items()}, 0, 0, details=True)
    curve = risk_curve(val, r, rules)
    curves["hybrid"], all_predictions["hybrid"] = curve, predictions
    summary["hybrid"] = dict(document=document, matched=match(curve, rules_overall),
                             changes=delta(combined, rules, val["y"]), fallback=hp,
                             amount_confusions=amount_confusions(val, predictions))
    write_json(OUT / "diagnostic_validation.json", dict(interpretation="reused validation; descriptive only",
                                                       source=BASE, methods=summary))
    packed_json(OUT / "diagnostic_curves.json.gz", curves)
    packed_json(OUT / "diagnostic_predictions.json.gz", dict(documents=all_predictions,
                scores={**{name: data.tolist() for name, data in scores.items()}, "hybrid_fallback": hybrid_scores.tolist()}))


def run():
    tables = load_tables()
    advanced = load_advanced(tables)
    assert sum(len(t["y"]) for t in tables.values()) == 18073
    with threadpool_limits(limits=1):
        runs = train_oof(tables["train"], advanced["train"])
        score_validation(tables["train"], tables["validation"], advanced, runs)


if __name__ == "__main__":
    run()
