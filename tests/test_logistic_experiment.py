import gzip
import json

import numpy as np

from operia.dataset import FIELDS
from operia.features import Transformer, load_tables
from operia.logistic_metrics import DocumentEvaluation, candidate_metrics, choose, group_candidates
from operia.logistic_numpy import sigmoid
from operia.train_logistic import OUTPUT, partition


def test_repeated_values_and_evidence_denominator_include_blank_page():
    metadata = [
        dict(image_id="page", field="total", value="24.00", rule_rejection=None),
        dict(image_id="page", field="total", value="24.00", rule_rejection="outside_label_geometry"),
        dict(image_id="page", field="total", value="25.00", rule_rejection=None),
    ]
    docs = [dict(id="page", profile="clean", values={**dict.fromkeys(FIELDS), "total": "24.00"}),
            dict(id="blank", profile="blur", values={**dict.fromkeys(FIELDS), "total": "24.00"})]
    scores = [.95, .94, .6]
    table = dict(metadata=metadata, y=[0, 1, 0], documents=docs)
    rankings = group_candidates(metadata, scores)
    assert len(rankings["page", "total"]) == 2
    assert choose(rankings["page", "total"], .7, .2)[1] == 0
    report, _ = DocumentEvaluation(table).evaluate(rankings, .7, .2)
    assert report["overall"]["slots"] == 14
    assert report["overall"]["documents"] == 2
    assert report["field/total"]["value"]["recall"] == .5
    assert report["field/total"]["evidence"]["recall"] == 0
    assert report["field/total"]["evidence_ceiling"] == .5
    rules = group_candidates(metadata, scores, deterministic=True)
    assert choose(rules["page", "total"], 0, 0, True) is None


def test_candidate_metrics_ignore_indeterminate_and_calibration_count():
    y, scores = np.asarray([0, 1, -1, 0]), np.asarray([0.2, .9, .99, .7])
    result = candidate_metrics(y, scores, curves=True)
    assert result["confusion_matrix"] == [[1, 1], [0, 1]]
    assert sum(r["count"] for r in result["calibration"]) == 3
    assert result["average_precision"] == 1.0


def test_portable_model_replays_validation_scores():
    model = json.loads((OUTPUT / "model.json").read_text())
    transformer = Transformer(**json.loads((OUTPUT / "transformer.json").read_text())["parameters"])
    tables = load_tables()
    val = tables["validation"]
    x = transformer.transform(val["raw"])[:, model["selected_mask"]]
    scores = sigmoid(x @ np.asarray(model["coefficients"]) + model["intercept"])
    with gzip.open(OUTPUT / "validation_predictions.json.gz", "rt") as stream:
        predictions = json.load(stream)
    np.testing.assert_allclose(scores, predictions["candidate_scores"], atol=1e-12)
    assert len(predictions["logistic"]) == len(predictions["deterministic"]) == 100*len(FIELDS)
    train = tables["train"]
    held = []
    for fold in json.loads((OUTPUT / "folds.json").read_text()):
        assert set(fold["fit"]).isdisjoint(fold["held"])
        families = {d["family"] for d in train["documents"] if d["id"] in fold["held"]}
        docs, _ = partition(train, families)
        assert sorted(d["id"] for d in docs["documents"]) == sorted(fold["held"])
        held.extend(fold["held"])
    assert sorted(held) == sorted(d["id"] for d in train["documents"])
