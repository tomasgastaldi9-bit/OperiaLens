import json

import numpy as np
import torch

from operia.neural_training import OUT, Config, MLP, batches, pair_groups, run_epoch


def test_pairs_keep_field_and_document_and_exclude_unknown_and_other_positives():
    tab = dict(y=[1, 1, 0, -1, 0, 0], metadata=[
        dict(image_id=d, field=f) for d,f in [("x","tax")]*4+[("x","total"),("y","tax")]])
    groups = pair_groups(tab)
    assert len(groups) == 1
    positive, negative = groups[0]
    assert list(zip(positive, negative)) == [(0, 2), (1, 2)]
    assert batches(tab, "bce").tolist() == [0, 1, 2, 4, 5]
    x = torch.ones((6, 3))
    model = MLP(3, Config((2,)))
    assert np.isclose(run_epoch(model, x, torch.tensor(tab["y"], dtype=torch.float32), groups, "pairwise"),
                      np.log(2))


def test_stopping_families_are_nested_and_validation_never_enters_folds():
    for objective in ("bce", "pairwise"):
        archive = json.loads((OUT / f"{objective}_training.json").read_text())
        assert archive["device"] == "cpu" and len(archive["runs"]) == 4
        for run in archive["runs"]:
            folds = run["folds"]
            assert sum(fold["held_documents"] for fold in folds) == 400
            for fold in folds:
                fit, stop, held = (set(fold[n]) for n in ("inner_fit", "inner_stop", "outer_held"))
                assert fit.isdisjoint(stop) and (fit | stop).isdisjoint(held)
                assert fit | stop == set(fold["outer_fit"])
                assert fit | stop | held == set(range(18))
                assert fold["refit"]["epochs_run"] == fold["stopping"]["chosen_epoch"]
