import gzip
import json

import numpy as np

from operia.advanced_features import load_advanced
from operia.features import load_tables
from operia.neural_evaluation import restore_inputs, restore_model
from operia.neural_training import OUT, configure_cpu, score


def test_frozen_validation_scores_replay_from_weights():
    configure_cpu()
    tables = load_tables()
    validation = tables["validation"]
    geometry = load_advanced(tables)["validation"]
    transform = json.loads((OUT / "transformer.json").read_text())
    x = restore_inputs(validation["raw"], geometry, transform)
    models = json.loads((OUT / "models.json").read_text())["models"]
    with gzip.open(OUT / "diagnostic_predictions.json.gz", "rt") as stream:
        artifact = json.load(stream)
    for key, model_info in models.items():
        model = restore_model(model_info)
        actual = score(model, x, model_info["center"])
        np.testing.assert_array_equal(actual, artifact["model_scores"][key])
    rules = artifact["documents"]["rules"]
    for method in ("bce_hybrid", "pairwise_hybrid"):
        rows = artifact["documents"][method]
        assert len(rows) == len(rules) == 700
        for fixed, current in zip(rules, rows, strict=True):
            if fixed["value"] is not None:
                assert (fixed["value"], fixed["candidate_index"]) == (current["value"], current["candidate_index"])


def test_pairwise_fallback_remains_disabled_if_oof_floor_is_missed():
    model = json.loads((OUT / "models.json").read_text())["policies"]["pairwise"]
    assert not model["fallback_policy"]["qualified"]
    d = json.loads((OUT / "diagnostic_validation.json").read_text())["methods"]
    assert d["pairwise_hybrid"]["document"]["overall"] == d["rules"]["document"]["overall"]
    assert all(r["document"]["overall"]["evidence_ceiling"] == 497/685 for r in d.values())
