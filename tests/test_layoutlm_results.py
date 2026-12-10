import gzip
import json

from operia.layoutlm_checkpoint import OUT


def test_experiment_preserves_frozen_denominators_and_rules():
    report = json.loads((OUT / "diagnostic_validation.json").read_text())
    methods = report["methods"]
    for name in ("neutral", "layout", "combined", "layoutlm_hybrid"):
        overall = methods[name]["document"]["overall"]
        assert overall["documents"] == 100
        assert overall["slots"] == 700
        assert overall["evidence_reachable"] == 497
    with gzip.open(OUT / "diagnostic_predictions.json.gz", "rt") as stream:
        result = json.load(stream)
    assert all(len(rows) == 700 for rows in result["documents"].values())
    assert all(len(scores) == 3625 for scores in result["scores"].values())
    changes = methods["layoutlm_hybrid"]["changes"]
    assert changes["removed"] == changes["changed"] == 0


def test_frozen_checkpoint_and_complete_training_folds():
    encoder = json.loads((OUT / "embeddings.json").read_text())
    smoke = json.loads((OUT / "smoke.json").read_text())
    grid = json.loads((OUT / "training_grid.json").read_text())
    assert encoder["revision"] == smoke["revision"] == grid["revision"]
    assert encoder["trainable_encoder_parameters"] == 0
    assert len(encoder["pages"]) == 500
    assert sum(row["candidates"] for row in encoder["pages"]) == 18073
    assert len(grid["records"]) == 6
    for run in grid["records"]:
        assert sum(fold["held_documents"] for fold in run["folds"]) == 400
        for fold in run["folds"]:
            fit, held = set(fold["fit_families"]), set(fold["held_families"])
            assert not fit & held and fit | held == set(range(18))
