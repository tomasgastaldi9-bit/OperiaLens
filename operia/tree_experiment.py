"""Train bounded CPU tree grids and compare frozen reference architectures."""
import gzip
import itertools
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from operia.advanced_features import load_advanced
from operia.dataset import FIELDS, write_json
from operia.features import load_tables, packed_json
from operia.logistic_metrics import DocumentEvaluation, candidate_metrics, group_candidates
from operia.model_protocol import grouped_folds
from operia.ranking_audit import amount_confusions, ranking_metrics
from operia.ranking_experiment import choices, delta, design, match, policy_table, risk_curve, rule_choices
from operia.train_logistic import partition, prepare

BASE = "a02f77acc1c634705bca1358ab350afbe138db0e"
OUT = Path("reports/session07")
SEED = 7
ARCHITECTURES = ("tree", "forest", "hist", "xgboost")
FEATURE_SETS = ("original", "geometry")
SETTINGS = {
    "tree": (dict(max_depth=4, min_samples_leaf=15), dict(max_depth=9, min_samples_leaf=6)),
    "forest": (dict(n_estimators=48, max_depth=5, min_samples_leaf=10),
               dict(n_estimators=64, max_depth=10, min_samples_leaf=4)),
    "hist": (dict(max_iter=60, max_leaf_nodes=7, min_samples_leaf=20),
             dict(max_iter=90, max_leaf_nodes=15, min_samples_leaf=14)),
    "xgboost": (dict(n_estimators=60, max_depth=2, min_child_weight=6),
                dict(n_estimators=90, max_depth=4, min_child_weight=3)),
}


def archive(path, compressed=False):
    blob = subprocess.check_output(["git", "show", f"{BASE}:reports/session06b/{path}"])
    return json.loads(gzip.decompress(blob) if compressed else blob)


def make_model(arch, index):
    kwargs = {**SETTINGS[arch][index], "random_state": SEED}
    if arch == "tree":
        return DecisionTreeClassifier(**kwargs)
    if arch == "forest":
        return RandomForestClassifier(**kwargs, max_features="sqrt", bootstrap=True, n_jobs=1)
    if arch == "hist":
        return HistGradientBoostingClassifier(**kwargs, learning_rate=.08,
                                              early_stopping=False, l2_regularization=1.)
    if arch == "xgboost":
        return XGBClassifier(**kwargs, tree_method="hist", device="cpu", learning_rate=.08,
                             reg_lambda=2., subsample=.9, colsample_bytree=.85, n_jobs=1)
    raise ValueError(arch)


def geometry_design(feature_set, xf, xh, af, ah, y):
    return design(("geometry",) if feature_set == "geometry" else (), xf, xh, af, ah, y)


def fit_estimator(architecture, config, x, y):
    model = make_model(architecture, config)
    start = perf_counter()
    model.fit(x[y >= 0], y[y >= 0])
    return model, perf_counter()-start


def name_of(architecture, features):
    return f"{architecture}_{features}"


def grouped_training(train, advanced):
    keys = list(itertools.product(ARCHITECTURES, FEATURE_SETS, (0, 1)))
    scores = {key: np.full(len(train["y"]), np.nan) for key in keys}
    timing = {key: [] for key in keys}
    for fold, (fit_docs, held_docs) in enumerate(grouped_folds(train["documents"], 5, seed=6)):
        ff = {train["documents"][i]["family"] for i in fit_docs}
        hf = {train["documents"][i]["family"] for i in held_docs}
        assert ff.isdisjoint(hf)
        fit, fi = partition(train, ff)
        held, hi = partition(train, hf)
        _, _, _, xf, xh = prepare(fit, held, False)
        y = np.asarray(fit["y"])
        yh = np.asarray(held["y"])
        for features in FEATURE_SETS:
            a, b, _ = geometry_design(features, xf, xh, advanced[fi], advanced[hi], y)
            for arch, config in itertools.product(ARCHITECTURES, (0, 1)):
                key = arch, features, config
                model, seconds = fit_estimator(arch, config, a, y)
                score = model.predict_proba(b)[:, 1]
                assert np.isnan(scores[key][hi]).all()
                scores[key][hi] = score
                fit_scores = model.predict_proba(a[y >= 0])[:, 1]
                timing[key].append(dict(fold=fold, fit_families=sorted(ff), held_families=sorted(hf),
                                        held_documents=len(held["documents"]), fit_seconds=seconds,
                                        fit_ap=float(average_precision_score(y[y >= 0], fit_scores)),
                                        held_ap=float(average_precision_score(yh[yh >= 0], score[yh >= 0]))))
    rules = rule_choices(train)
    runs = []
    for (arch, features, config), score in scores.items():
        assert np.isfinite(score).all()
        ranking = group_candidates(train["metadata"], score)
        policy, trials = policy_table(ranking, train)
        fallback, fallback_trials = policy_table(ranking, train, rules)
        runs.append(dict(architecture=arch, features=features, config=config, policy=policy, trials=trials,
                         fallback=fallback, fallback_trials=fallback_trials, folds=timing[arch, features, config],
                         candidate=candidate_metrics(np.asarray(train["y"]), score),
                         ranking=ranking_metrics(train, ranking)))
    packed_json(OUT / "oof_scores.json.gz", {f"{name_of(a,f)}:{c}": s.tolist() for (a,f,c),s in scores.items()})
    return runs


def details(model, names):
    sizes = []
    if hasattr(model, "tree_"):
        trees = [model]
    elif isinstance(model, RandomForestClassifier):
        trees = model.estimators_
    else:
        trees = []
    for est in trees:
        sizes.append((est.tree_.max_depth, est.tree_.n_leaves, est.tree_.node_count))
    if isinstance(model, HistGradientBoostingClassifier):
        for stage in model._predictors:
            for tree in stage:
                sizes.append((int(tree.get_max_depth()), int(tree.get_n_leaf_nodes()), len(tree.nodes)))
    if isinstance(model, XGBClassifier):
        frame = model.get_booster().get_dump(dump_format="json")

        def visit(node, depth=0):
            if "leaf" in node:
                return depth, 1, 1
            children = [visit(child, depth+1) for child in node["children"]]
            return max(v[0] for v in children), sum(v[1] for v in children), 1+sum(v[2] for v in children)

        sizes = [visit(json.loads(tree)) for tree in frame]
    importance = getattr(model, "feature_importances_", None)
    return dict(trees=len(sizes), max_depth=int(max(s[0] for s in sizes)), total_leaves=int(sum(s[1] for s in sizes)),
                total_nodes=int(sum(s[2] for s in sizes)),
                internal_importance=None if importance is None else {
                    name: float(value) for name, value in zip(names, importance, strict=True)})


def candidate_slices(table, scores):
    y = np.asarray(table["y"])
    groups = {"overall": np.ones(len(y), dtype=bool)}
    for key, values in (("field", FIELDS), ("profile", sorted({r["profile"] for r in table["metadata"]}))):
        observed = np.array([r[key] for r in table["metadata"]])
        groups.update({f"{key}/{value}": observed == value for value in values})
    return {key: candidate_metrics(y[mask], scores[mask]) for key, mask in groups.items()
            if len(np.unique(y[mask & (y >= 0)])) == 2}


def diagnostic(tables, advanced, runs):
    train, val = tables["train"], tables["validation"]
    best = {name_of(a, f): max((r for r in runs if r["architecture"] == a and r["features"] == f),
            key=lambda r: (r["policy"]["value_f1"], r["policy"]["evidence_f1"], -r["config"]))
            for a, f in itertools.product(ARCHITECTURES, FEATURE_SETS)}
    fallback = max(runs, key=lambda r: (r["fallback"]["evidence_correct"], r["fallback"]["precision"],
                                         r["policy"]["value_f1"]))
    write_json(OUT / "training_grid.json", dict(source=BASE, settings=SETTINGS, seed=SEED, runs=runs,
        chosen={k: dict(config=r["config"], policy=r["policy"]) for k, r in best.items()},
        fallback={k: fallback[k] for k in ("architecture", "features", "config", "fallback")}))
    transformer, legacy_names, mask, xf, xv = prepare(train, val, False)
    write_json(OUT / "legacy_transformer.json", dict(names=legacy_names, mask=mask.tolist(),
                                                   parameters=asdict(transformer)))
    y = np.asarray(train["y"])
    models, scores, policies, diagnostics = {}, {}, {}, {}
    targets = dict(best)
    base_name = name_of(fallback["architecture"], fallback["features"])
    if fallback["config"] != best[base_name]["config"]:
        targets["fallback_estimator"] = fallback
        base_name = "fallback_estimator"
    (OUT / "models").mkdir(exist_ok=True)
    for name, config in targets.items():
        arch, features = config["architecture"], config["features"]
        xfit, xval, stats = geometry_design(features, xf, xv, advanced["train"], advanced["validation"], y)
        model, fit_seconds = fit_estimator(arch, config["config"], xfit, y)
        xnames = [*legacy_names, *stats.get("columns", []),
                  *[f"{n}__missing" for n in stats.get("columns", [])]]
        model_file = OUT / "models" / f"{name}.joblib"
        joblib.dump(model, model_file, compress=3)
        samples = []
        for _ in range(7):
            start = perf_counter()
            model.predict_proba(xval)
            samples.append((perf_counter()-start)*1000)
        models[name] = dict(architecture=arch, features=features, config=config["config"], parameters={key: "NaN" if isinstance(value, float) and np.isnan(value) else value
                                                                 for key, value in model.get_params().items()},
                            numeric=stats, columns=xnames, **details(model, xnames))
        diagnostics[name] = dict(fit_seconds=fit_seconds, model_bytes=model_file.stat().st_size,
                                 batch_rows=len(xval), median_inference_ms=float(np.median(samples)),
                                 p95_inference_ms=float(np.quantile(samples, .95)))
        scores[name] = model.predict_proba(xval)[:, 1]
        policies[name] = config["policy"]
    write_json(OUT / "models.json", models)
    old = archive("diagnostic_validation.json")["methods"]
    old_curves = archive("diagnostic_curves.json.gz", True)
    old_predictions = archive("diagnostic_predictions.json.gz", True)
    names = ("rules", "original_logistic", "geometry", "interactions_no_arithmetic", "hybrid")
    results = {name: old[name] for name in names}
    curves = {name: old_curves[name] for name in names}
    predictions = {name: old_predictions["documents"][name] for name in names}
    rules = rule_choices(val)
    baseline = old["rules"]["document"]["overall"]
    rule_scores = np.asarray([r["rule_rejection"] is None for r in val["metadata"]], dtype=float)
    results["rules"]["candidate_by_slice"] = candidate_slices(val, rule_scores)
    results["rules"]["ranking"] = ranking_metrics(val, {key: [p] for key, p in rules.items()})
    for name in names[1:]:
        score_name = "hybrid_fallback" if name == "hybrid" else name
        ref_scores = np.asarray(old_predictions["scores"][score_name])
        results[name]["candidate_by_slice"] = candidate_slices(val, ref_scores)
    locate = {(r["image_id"], r["field"], r["candidate_index"]): i for i, r in enumerate(val["metadata"])}
    hybrid_selected = {(r["image_id"], r["field"]): [(r["score"], locate[
        (r["image_id"], r["field"], r["candidate_index"])], r["value"])]
        for r in predictions["hybrid"] if r["candidate_index"] is not None}
    results["hybrid"]["ranking"] = ranking_metrics(val, hybrid_selected)
    evaluator = DocumentEvaluation(val)
    for name in best:
        ranking = group_candidates(val["metadata"], scores[name])
        policy = policies[name]
        document, predictions[name] = evaluator.evaluate(ranking, policy["threshold"], policy["margin"], details=True)
        curves[name] = risk_curve(val, ranking)
        results[name] = dict(document=document, candidate_by_slice=candidate_slices(val, scores[name]),
                             ranking=ranking_metrics(val, ranking), matched=match(curves[name], baseline),
                             changes=delta(choices(ranking, policy), rules, val["y"]),
                             monetary_confusions=amount_confusions(val, predictions[name]),
                             resources=diagnostics[name])
    ranking = group_candidates(val["metadata"], scores[base_name])
    fallback_policy = fallback["fallback"]
    combined = {**choices(ranking, fallback_policy), **rules}
    document, predictions["nonlinear_hybrid"] = evaluator.evaluate(
        {key: [row] for key,row in combined.items()}, 0, 0, details=True)
    curves["nonlinear_hybrid"] = risk_curve(val, ranking, rules)
    results["nonlinear_hybrid"] = dict(document=document, changes=delta(combined, rules, val["y"]),
                                     fallback=base_name, policy=fallback_policy,
                                     ranking=ranking_metrics(val, {key: [row] for key,row in combined.items()}),
                                     candidate_by_slice=candidate_slices(val, scores[base_name]),
                                     matched=match(curves["nonlinear_hybrid"], baseline),
                                     resources=diagnostics[base_name],
                                     monetary_confusions=amount_confusions(val, predictions["nonlinear_hybrid"]))
    write_json(OUT / "diagnostic_validation.json", dict(source=BASE, interpretation="reused validation; descriptive only",
                                                     methods=results, resources=diagnostics))
    packed_json(OUT / "diagnostic_predictions.json.gz", dict(documents=predictions,
                new_candidate_scores={key: value.tolist() for key, value in scores.items()}))
    packed_json(OUT / "risk_coverage.json.gz", curves)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    tables = load_tables()
    advanced = load_advanced(tables)
    assert sum(len(t["documents"]) for t in tables.values()) == 500
    assert sum(len(t["y"]) for t in tables.values()) == 18073
    with threadpool_limits(limits=1):
        runs = grouped_training(tables["train"], advanced["train"])
        diagnostic(tables, advanced, runs)


if __name__ == "__main__":
    run()
