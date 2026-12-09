import gzip
import json

import cv2
import numpy as np
import pytest

from operia.dataset import degrade
from operia.features import CATEGORICAL, NUMERIC, Transformer, load_tables
from operia.jpeg_study import OUT, local_contrast, simulate
from operia.model_protocol import grouped_folds, select_values


def test_factorial_reproduces_compound_without_shortcut():
    gray = np.full((510, 760), 255, np.uint8)
    cv2.putText(gray, "Invoice 12.34", (80, 100), cv2.FONT_HERSHEY_SIMPLEX, .55, 0, 1)
    assert np.array_equal(simulate(gray, False, False, False), gray)
    assert np.array_equal(simulate(gray, True, True, True), degrade(gray, "jpeg_low_resolution", 0)[0])
    enhanced = local_contrast(gray)
    assert enhanced.dtype == np.uint8 and enhanced.shape == gray.shape


def row(n=1, label="known"):
    return {**dict.fromkeys(NUMERIC, n), **dict.fromkeys(CATEGORICAL, label)}


def test_fit_is_train_only_and_handles_missing_unknown_and_constant_features():
    t = {"split": "train", "raw": [row(1), row(3), row(100, "indeterminate")], "y": [0, 1, -1]}
    pipeline = Transformer.fit(t)
    assert pipeline.medians[0] == 2
    assert pipeline.categories["field"] == ["known"]
    x = pipeline.transform([row(None), row(100, "novel")])
    assert x[0, 0] == 0 and x[0, len(NUMERIC)] == 1
    assert x[1, 0] == 98
    assert x[1, pipeline.columns.index("field=<UNKNOWN>")] == 1
    with pytest.raises(ValueError, match="only"):
        Transformer.fit({**t, "split": "validation"})
    assert Transformer.fit({**t, "raw": [row(1), row(1), row()]}).scales[0] == 1


def test_saved_training_artifacts_and_grouped_split():
    tables = load_tables()
    train = tables["train"]
    validator = tables["validation"]
    assert {r["family"] for r in train["metadata"]}.isdisjoint(r["family"] for r in validator["metadata"])
    spec = json.loads((OUT / "transformer.json").read_text())
    transformer = Transformer(**spec["parameters"])
    for t in tables.values():
        split = t["split"]
        x = np.load(OUT / f"{split}_X.npz")["X"]
        labels = np.load(OUT / f"{split}_y.npz")
        meta = json.loads(gzip.decompress((OUT / f"{split}_evaluation.json.gz").read_bytes()))
        assert x.shape == (len(t["raw"]), len(spec["columns"]))
        np.testing.assert_array_equal(x, transformer.transform(t["raw"]))
        np.testing.assert_array_equal(labels["supervised_mask"], labels["y"] != -1)
        assert len(meta["candidates"]) == len(x) == len(labels["y"])
        assert any(r["rule_rejection"] is not None for r in meta["candidates"])
        assert not any(key in col.lower() for col in transformer.columns
                       for key in ("family", "original", "iou", "rule_rejection", "truth", "image_id"))
    held = []
    for fit, validation in grouped_folds(train["metadata"]):
        assert {train["metadata"][i]["family"] for i in fit}.isdisjoint(
            train["metadata"][i]["family"] for i in validation)
        held.extend(validation)
    assert sorted(held) == list(range(len(train["raw"])))


def test_document_ranking_deduplicates_values_and_abstains():
    meta = [dict(image_id="d", field="total", value=value) for value in ("10.00", "10.00", "11.00")]
    docs = [{"id": "d"}, {"id": "no-candidates"}]
    selected = select_values([.9, .95, .6], meta, docs, threshold=.7, margin=.1)
    assert selected["d"]["total"] == "10.00"
    assert selected["d"]["tax"] is None
    assert all(v is None for v in selected["no-candidates"].values())
    assert select_values([.94, .95, .9], meta, docs, threshold=.7, margin=.1)["d"]["total"] is None
