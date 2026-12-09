"""Train and evaluate the first supervised ranker on frozen pilot V2."""
from collections import defaultdict
import itertools
import warnings
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from operia.dataset import write_json
from operia.features import Transformer, load_tables, packed_json
from operia.logistic_metrics import DocumentEvaluation, candidate_metrics, group_candidates
from operia.logistic_numpy import sigmoid
from operia.model_protocol import grouped_folds

SOURCE = "46a64c6dcb3a8699c4471f464debb7e7e0edddfd"
OUTPUT = Path("reports/session06")
REDUNDANT = ("label_below_gap", "label_right_gap", "label_left_offset", "field_distinct_values", "alpha_fraction")
POLICIES = tuple(itertools.product((.05, .2, .35, .5, .65, .8, .95), (0., .05, .15)))


def partition(table, families):
    idx = np.array([i for i, r in enumerate(table["metadata"]) if r["family"] in families], dtype=int)
    result = {key: [table[key][i] for i in idx] for key in ("metadata", "raw", "y")}
    result["documents"] = [r for r in table["documents"] if r["family"] in families]
    result["split"] = table["split"]
    return result, idx


def prepare(fit, held, ablation):
    transformer = Transformer.fit(fit)
    names = np.array(transformer.columns)
    selected = np.ones(len(names), dtype=bool)
    if ablation:
        selected = np.array([n.removesuffix("__missing") not in REDUNDANT for n in names])
    xfit = transformer.transform(fit["raw"])[:, selected].astype(np.float64)
    xheld = transformer.transform(held["raw"])[:, selected].astype(np.float64)
    return transformer, names[selected].tolist(), selected, xfit, xheld


def fit_model(x, y, c, balanced):
    mask = y >= 0
    model = LogisticRegression(C=c, class_weight="balanced" if balanced else None,
                               solver="lbfgs", max_iter=1000, tol=1e-7, random_state=6)
    start = perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x[mask], y[mask])
    elapsed = perf_counter()-start
    model_info = dict(steps=int(model.n_iter_[0]), converged=not any(
        issubclass(w.category, ConvergenceWarning) for w in captured), train_seconds=elapsed,
        coefficients=model.coef_[0].tolist(), intercept=float(model.intercept_[0]),
        warnings=[str(w.message) for w in captured],
        label_counts=np.bincount(y[mask], minlength=2).tolist())
    return model, model_info


def find_policy(scores, table):
    evaluator = DocumentEvaluation(table)
    ranking = group_candidates(table["metadata"], scores)
    results = []
    for threshold, margin in POLICIES:
        report, _ = evaluator.evaluate(ranking, threshold, margin)
        results.append(dict(threshold=threshold, margin=margin, value_f1=report["macro_value_f1"],
                            evidence_f1=report["macro_evidence_f1"], coverage=report["overall"]["coverage"]))
    best = max(results, key=lambda row: (row["value_f1"], row["evidence_f1"]))
    return best, results


def cross_validate(train):
    folds = grouped_folds(train["documents"], folds=5, seed=6)
    fitted = defaultdict(list)
    for fold, (fit_idx, held_idx) in enumerate(folds):
        fit_families = {train["documents"][i]["family"] for i in fit_idx}
        held_families = {train["documents"][i]["family"] for i in held_idx}
        assert fit_families.isdisjoint(held_families)
        fit, _ = partition(train, fit_families)
        held, indices = partition(train, held_families)
        assert len(held["documents"]) == len(held_idx)
        y_fit, y_held = np.asarray(fit["y"]), np.asarray(held["y"])
        evaluator = DocumentEvaluation(held)
        for ablation in (False, True):
            _, names, _, x_fit, x_held = prepare(fit, held, ablation)
            for c, balanced in itertools.product((.1, 1., 10.), (False, True)):
                key = (c, balanced, ablation)
                model, info = fit_model(x_fit, y_fit, c, balanced)
                scores = model.predict_proba(x_held)[:, 1]
                candidate = candidate_metrics(y_held, scores)
                records = dict(fold=fold, fit_families=sorted(fit_families), held_families=sorted(held_families),
                               fit_documents=len(fit["documents"]), held_documents=len(held["documents"]),
                               held_ids=[d["id"] for d in held["documents"]], columns=names,
                               **info, candidate=candidate)
                fitted[key].append((indices, scores, evaluator, records))
    write_json(OUTPUT / "folds.json", [dict(fold=i, fit=[train["documents"][j]["id"] for j in fit],
                                          held=[train["documents"][j]["id"] for j in held])
                                      for i, (fit, held) in enumerate(folds)])
    runs, all_scores = [], {}
    for k, fits in fitted.items():
        c, balanced, ablation = k
        name = f"c{c}_balanced{int(balanced)}_ablation{int(ablation)}"
        scores = np.full(len(train["y"]), np.nan)
        for indices, predictions, _, _ in fits:
            assert np.isnan(scores[indices]).all()
            scores[indices] = predictions
        assert np.isfinite(scores).all()
        policy, trials = find_policy(scores, train)
        stats = []
        for indices, values, evaluator, record in fits:
            ranking = group_candidates(evaluator.metadata, values)
            document, _ = evaluator.evaluate(ranking, policy["threshold"], policy["margin"])
            stats.append({**record, "document": document})
        runs.append(dict(name=name, c=c, balanced=balanced, ablation=ablation, policy=policy,
                         policy_trials=trials, candidate=candidate_metrics(np.asarray(train["y"]), scores),
                         folds=stats))
        all_scores[name] = scores.tolist()
    winner = max(runs, key=lambda r: (r["policy"]["value_f1"], r["policy"]["evidence_f1"],
                                     r["candidate"]["average_precision"]))
    write_json(OUTPUT / "cross_validation.json", dict(selection="max macro value F1, then macro evidence F1, then AP",
                                                     winner=winner["name"], runs=runs))
    packed_json(OUTPUT / "oof_predictions.json.gz", all_scores)
    return winner, folds


def learning_curve(train, folds, winner):
    report = []
    policy = winner["policy"]
    for fold, (fit_idx, held_idx) in enumerate(folds):
        fit_families = sorted({train["documents"][i]["family"] for i in fit_idx})
        held_families = {train["documents"][i]["family"] for i in held_idx}
        np.random.default_rng(600+fold).shuffle(fit_families)
        held, _ = partition(train, held_families)
        for number in (4, 8, 12, len(fit_families)):
            fit, _ = partition(train, set(fit_families[:number]))
            _, _, _, xf, xh = prepare(fit, held, winner["ablation"])
            model, info = fit_model(xf, np.asarray(fit["y"]), winner["c"], winner["balanced"])
            scores = model.predict_proba(xh)[:, 1]
            candidate = candidate_metrics(np.asarray(held["y"]), scores)
            document, _ = DocumentEvaluation(held).evaluate(
                group_candidates(held["metadata"], scores), policy["threshold"], policy["margin"])
            report.append(dict(fold=fold, size=number, full=number == len(fit_families),
                               families=fit_families[:number], held=sorted(held_families),
                               images=len(fit["documents"]), held_images=len(held["documents"]),
                               average_precision=candidate["average_precision"], macro_value_f1=document["macro_value_f1"],
                               macro_evidence_f1=document["macro_evidence_f1"], converged=info["converged"]))
    write_json(OUTPUT / "learning_curve.json", report)


def evaluate_validation(train, validation, winner):
    transformer, names, mask, xf, xv = prepare(train, validation, winner["ablation"])
    model, info = fit_model(xf, np.asarray(train["y"]), winner["c"], winner["balanced"])
    y = np.asarray(validation["y"])
    samples = []
    for _ in range(25):
        start = perf_counter()
        model.predict_proba(xv)
        samples.append((perf_counter()-start)*1000)
    scores = model.predict_proba(xv)[:, 1]
    # The portable artifact uses the exact fitted coefficients and the saved transform.
    np.testing.assert_allclose(scores, sigmoid(xv @ np.asarray(info["coefficients"]) + info["intercept"]), atol=1e-12)
    policy = winner["policy"]
    latency_start = perf_counter()
    ranking = group_candidates(validation["metadata"], scores)
    evaluator = DocumentEvaluation(validation)
    ranked, predictions = evaluator.evaluate(ranking, policy["threshold"], policy["margin"], details=True)
    rank_ms = (perf_counter()-latency_start)*1000
    confidence = [r["mean_confidence"] for r in validation["raw"]]
    baseline_rank = group_candidates(validation["metadata"], confidence, deterministic=True)
    baseline, baseline_predictions = evaluator.evaluate(baseline_rank, 0, 0, deterministic=True, details=True)
    for name in ("overall", *[key for key in baseline if key.startswith("profile/")]):
        assert baseline[name]["slots"] == ranked[name]["slots"]
        assert baseline[name]["evidence_ceiling"] == ranked[name]["evidence_ceiling"]
    chosen = {k: winner[k] for k in ("name", "c", "balanced", "ablation", "policy")}
    model_artifact = dict(source_commit=SOURCE, implementation="sklearn.linear_model.LogisticRegression",
                          sklearn=sklearn.__version__, config=chosen, columns=names, selected_mask=mask.tolist(), **info)
    write_json(OUTPUT / "model.json", model_artifact)
    write_json(OUTPUT / "transformer.json", dict(columns=transformer.columns, parameters=asdict(transformer)))
    errors = dict(false_positive=[r for r in predictions if r["value"] is not None and not r["evidence_correct"]][:12],
                  false_negative=[r for r in predictions if r["expected"] is not None and not r["evidence_correct"]][:12],
                  recovered_rejected=[r for r in predictions if r["candidate_rejected"] and r["evidence_correct"]][:12])
    profiles = np.array([r["profile"] for r in validation["metadata"]])
    slices = {p: candidate_metrics(y[profiles == p], scores[profiles == p]) for p in sorted(set(profiles))}
    metrics = dict(config=chosen, candidate=candidate_metrics(y, scores, curves=True), candidate_by_profile=slices,
                   logistic=ranked, deterministic=baseline,
                   rejected_correct_selections=sum(r["candidate_rejected"] and r["evidence_correct"] for r in predictions),
                   representative_errors=errors, latency=dict(unit="ms", prediction_batch_candidates=len(y),
                       prediction_batch_p50=float(np.median(samples)), prediction_batch_p95=float(np.quantile(samples, .95)),
                       ranking_and_evaluation=rank_ms))
    write_json(OUTPUT / "validation.json", metrics)
    packed_json(OUTPUT / "validation_predictions.json.gz",
                dict(candidate_scores=scores.tolist(), logistic=predictions, deterministic=baseline_predictions))
    return metrics


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tables = load_tables()
    assert sum(len(t["y"]) for t in tables.values()) == 18073
    train = tables["train"]
    with threadpool_limits(limits=1):
        winner, folds = cross_validate(train)
        learning_curve(train, folds, winner)
        return evaluate_validation(train, tables["validation"], winner)


if __name__ == "__main__":
    run()
