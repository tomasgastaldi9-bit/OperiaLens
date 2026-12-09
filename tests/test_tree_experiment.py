import gzip
import json

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from operia.advanced_features import load_advanced
from operia.features import load_tables
from operia.tree_experiment import OUT
from operia.tree_interpretation import restore_inputs


def test_grouped_results_use_the_same_documents_and_frozen_ceiling():
    grid = json.loads((OUT / "training_grid.json").read_text())
    assert len(grid["runs"]) == 16
    assert all(sum(f["held_documents"] for f in r["folds"]) == 400 for r in grid["runs"])
    assert all(set(f["held_families"]).isdisjoint(f["fit_families"]) and
               all(i < 18 for i in f["held_families"]) for r in grid["runs"] for f in r["folds"])
    doc = json.loads((OUT / "diagnostic_validation.json").read_text())["methods"]
    assert all(r["document"]["overall"]["evidence_reachable"] == 497 for r in doc.values())
    assert all(r["document"]["overall"]["slots"] == 700 for r in doc.values())
    changes = doc["nonlinear_hybrid"]["changes"]
    assert changes["removed"] == changes["changed"] == 0
    with gzip.open(OUT / "diagnostic_predictions.json.gz", "rt") as stream:
        result = json.load(stream)["documents"]
    hybrid = {(r["image_id"], r["field"]): r for r in result["nonlinear_hybrid"]}
    for r in result["rules"]:
        if r["value"] is not None:
            output = hybrid[r["image_id"], r["field"]]
            assert (output["value"], output["candidate_index"]) == (r["value"], r["candidate_index"])


def test_model_replay_from_saved_architecture_and_transforms():
    tables = load_tables()
    val = tables["validation"]
    advanced = load_advanced(tables)["validation"]
    with gzip.open(OUT / "diagnostic_predictions.json.gz", "rt") as stream:
        scores = json.load(stream)["new_candidate_scores"]
    with threadpool_limits(limits=1):
        for name in ("forest_original", "xgboost_geometry"):
            model = joblib.load(OUT / "models" / f"{name}.joblib")
            x, _ = restore_inputs(name, val["raw"], advanced)
            np.testing.assert_allclose(model.predict_proba(x)[:, 1], scores[name], atol=1e-12)


def test_tree_shap_is_additive_in_raw_margin():
    report = json.loads((OUT / "interpretation.json").read_text())
    assert len(report["shap_examples"]) == 3
    for row in report["shap_examples"]:
        np.testing.assert_allclose(row["baseline_logit"] + sum(row["contributions"].values()),
                                   row["logit"], atol=2e-5)
