"""Held-cohort permutation tests and exact TreeSHAP for CPU XGBoost."""
import gzip
import json
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from xgboost import DMatrix

from operia.advanced_features import COLUMNS, load_advanced, transform_numeric
from operia.dataset import write_json
from operia.features import Transformer, load_tables
from operia.logistic_metrics import group_candidates
from operia.ranking_audit import ranking_metrics
from operia.tree_experiment import OUT, archive, name_of
from operia.logistic_numpy import sigmoid
from operia.ranking_experiment import rule_choices

GROUPS = {
    "new_geometry": ("anchor_cost", "anchor_dx", "anchor_dy", "horizontal_overlap", "vertical_overlap",
                     "row_offset", "column_offset", "competing_cost", "own_minus_other", "own_nearer",
                     "relative_rank", "gap_to_best", "gap_to_other_candidate", "confidence_rank", "neighbor_count"),
    "field_indicators": ("field=",),
    "ocr_confidence": ("mean_confidence", "min_confidence", "confidence_delta"),
    "old_anchor": ("anchor_label=", "label_edits", "matching_labels", "label_dx", "label_dy", "label_right_gap",
                   "label_below_gap", "label_left_offset"),
    "text_shape": ("span_tokens", "character_count", "digit_fraction", "alpha_fraction",
                   "punctuation_fraction", "text_format="),
}


def restore_inputs(name, raw, advanced):
    info = json.loads((OUT / "models.json").read_text())[name]
    legacy = json.loads((OUT / "legacy_transformer.json").read_text())
    transform = Transformer(**legacy["parameters"])
    x = transform.transform(raw)[:, legacy["mask"]].astype(np.float64)
    new = info["numeric"]
    if new:
        columns = [COLUMNS.index(c) for c in new["columns"]]
        stats = tuple(np.asarray(new[key]) for key in ("medians", "means", "scales"))
        x = np.column_stack((x, transform_numeric(advanced[:, columns], stats)))
    if x.shape[1] != len(info["columns"]):
        raise ValueError("Model schema does not match restored features")
    return x, info["columns"]


def permutation(model, x, names, table, repeats=5):
    y = np.asarray(table["y"])
    valid = y >= 0
    rng = np.random.default_rng(7)

    def measure(x):
        p = model.predict_proba(x)[:, 1]
        rank = ranking_metrics(table, group_candidates(table["metadata"], p))["overall"]
        return np.array([average_precision_score(y[valid], p[valid]), rank["top1_given_positive"]])

    baseline = measure(x)
    importance = {}
    field = np.array([r["field"] for r in table["metadata"]])
    for key, group in GROUPS.items():
        indices = [i for i, n in enumerate(names) if any(n.removesuffix("__missing") == value or
                   (value.endswith("=") and n.startswith(value)) for value in group)]
        if not indices:
            continue
        drops = []
        for _ in range(repeats):
            shuffled = x.copy()
            permutation = np.arange(len(x))
            if key == "field_indicators":
                rng.shuffle(permutation)
            else:
                for value in np.unique(field):
                    rows = np.flatnonzero(field == value)
                    permutation[rows] = rng.permutation(rows)
            shuffled[:, indices] = x[permutation][:, indices]
            drops.append((baseline-measure(shuffled)).tolist())
        importance[key] = dict(columns=[names[i] for i in indices], drops=drops,
                               mean_drop=np.mean(drops, 0).tolist(), sd=np.std(drops, 0, ddof=1).tolist())
    return dict(metrics=["average_precision", "conditional_top1"], baseline=baseline.tolist(), groups=importance)


def explain_xgboost(booster, matrix, names, indices):
    featured = DMatrix(matrix[indices])
    contributions = booster.predict(featured, pred_contribs=True)
    margins = booster.predict(featured, output_margin=True)
    np.testing.assert_allclose(contributions.sum(1), margins, atol=2e-5)
    return [dict(index=int(i), baseline_logit=float(row[-1]), logit=float(margin),
                 contributions={name: float(weight) for name, weight in zip(names, row[:-1], strict=True)},
                 strongest=[dict(feature=names[j], contribution=float(row[j]), value=float(matrix[i, j]))
                            for j in np.argsort(-np.abs(row[:-1]))[:8]])
            for i, row, margin in zip(indices, contributions, margins)]



def reference_resources(val, advanced):
    metadata = archive("models.json")
    base = Transformer(**metadata["legacy_transformer"])
    x = base.transform(val["raw"])[:, metadata["legacy_mask"]].astype(np.float64)
    resources = {}
    with threadpool_limits(limits=1):
        for name in ("geometry", "interactions_no_arithmetic"):
            record = metadata["fits"][name]
            numeric = record["numeric"]
            indices = [COLUMNS.index(column) for column in numeric["columns"]]
            stats = tuple(np.asarray(numeric[k]) for k in ("medians", "means", "scales"))
            matrix = np.column_stack((x, transform_numeric(advanced[:, indices], stats)))
            coefficients = np.asarray(record["coefficients"])
            elapsed = []
            for _ in range(7):
                start = perf_counter()
                sigmoid(matrix @ coefficients + record["intercept"])
                elapsed.append((perf_counter()-start)*1000)
            resources[name] = dict(fit_seconds=record["train_seconds"], batch_rows=len(x),
                                   median_inference_ms=float(np.median(elapsed)),
                                   json_estimator_bytes=len(json.dumps({"coefficients": record["coefficients"],
                                                                       "intercept": record["intercept"]}).encode()))
    start = perf_counter()
    rule_choices(val)
    resources["rules"] = dict(fit_seconds=0., selection_ms=(perf_counter()-start)*1000)
    return resources


def run():
    tables = load_tables()
    val = tables["validation"]
    advanced = load_advanced(tables)["validation"]
    training = json.loads((OUT / "training_grid.json").read_text())
    strongest = max(training["runs"], key=lambda r: (r["policy"]["value_f1"], r["policy"]["evidence_f1"]))
    chosen = name_of(strongest["architecture"], strongest["features"])
    model = joblib.load(OUT / "models" / f"{chosen}.joblib")
    x, names = restore_inputs(chosen, val["raw"], advanced)
    with threadpool_limits(limits=1):
        importance = permutation(model, x, names, val)
    xgb_name = "xgboost_geometry"
    xgb = joblib.load(OUT / "models" / f"{xgb_name}.joblib")
    x, names = restore_inputs(xgb_name, val["raw"], advanced)
    reported = json.loads(gzip.decompress((OUT / "diagnostic_predictions.json.gz").read_bytes()))
    predictions = reported["documents"][xgb_name]
    locate = {(r["image_id"], r["field"], r["candidate_index"]): i for i, r in enumerate(val["metadata"])}
    examples = []
    for correct in (True, False):
        r = next(r for r in predictions if r["expected"] is not None and r["value"] is not None
                 and r["evidence_correct"] == correct and r["field"] in ("subtotal", "tax", "total"))
        examples.append(r)
    indices = [locate[(r["image_id"], r["field"], r["candidate_index"])] for r in examples]
    missed = next(r for r in predictions if r["value"] is None and r["evidence_reachable"])
    indices.append(next(i for i, row in enumerate(val["metadata"])
                        if (row["image_id"], row["field"]) == (missed["image_id"], missed["field"]) and val["y"][i] == 1))
    examples.append(missed)
    shap = explain_xgboost(xgb.get_booster(), x, names, indices)
    scores = reported["new_candidate_scores"][xgb_name]
    for explanation in shap:
        i = explanation["index"]
        explanation.update(metadata=val["metadata"][i], score=scores[i], supervised_label=val["y"][i])
    write_json(OUT / "interpretation.json", dict(
        validation="diagnostic; no selection", permutation_model=chosen, permutation=importance,
        shap_model=xgb_name, shap_units="raw logit (TreeSHAP native predictor)",
        shap_examples=shap, selected_examples=examples,
        reference_resources=reference_resources(val, advanced)))


if __name__ == "__main__":
    run()
