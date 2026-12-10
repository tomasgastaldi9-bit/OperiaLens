import gzip
import json
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open

from operia.layoutlm_embeddings import pool
from operia.peft_control import OUT
from operia.peft_experiment import MODES, pooling_weights, select_pages


def test_differentiable_pool_matches_frozen_candidate_representation():
    plan = dict(ids=[101,10,11,12,102], spans=[([0],[1],"tax"),([],[],"total")],
                all_positions={0:[1,2],1:[3]})
    hidden = np.arange(15,dtype=np.float32).reshape(5,3)
    word, label, context = pooling_weights(plan)
    tensor = torch.from_numpy(hidden).requires_grad_(True)
    actual = torch.cat((word@tensor,label@tensor,context),dim=1)
    expected,_ = pool(plan,hidden)
    np.testing.assert_allclose(actual.detach().numpy(),expected)
    actual.sum().backward()
    assert tensor.grad[1,0] != 0 and tensor.grad[-1,0] == 0


def test_fit_sampling_keeps_whole_distinct_originals_and_excludes_held_families():
    pages = [SimpleNamespace(id=f"{f}-{i}-{v}",family=f,original=4*f+i,split="train",
                             labels=torch.tensor([0,1,-1]))
              for f in range(3) for i in range(4) for v in range(5)]
    subset = select_pages(pages,{0,2},seed=910)
    assert len(subset) == 4 and len({p.original for p in subset}) == 4
    assert {p.family for p in subset} == {0,2}
    assert [p.id for p in subset] == [p.id for p in select_pages(pages,{0,2},seed=910)]


def test_saved_artifacts_and_splits_preserve_the_frozen_experiment():
    for mode in MODES:
        result = json.loads((OUT/f"{mode}.json").read_text())
        diag = result["diagnostic"]["document"]["overall"]
        assert (diag["documents"],diag["slots"],diag["evidence_reachable"]) == (100,700,497)
        assert sum(f["inference"]["pages"] for f in result["folds"]) == 400
        for fold in result["folds"]:
            fit,held = set(fold["fit_families"]),set(fold["held_families"])
            assert not fit & held and fit | held == set(range(18))
            assert all(row["family"] in fit for row in fold["fit"]["records"])
        with gzip.open(OUT/f"{mode}_scores.json.gz","rt") as bundle:
            scores = json.load(bundle)
        assert len(scores["oof"]) == 14448 and len(scores["validation"]) == 3625
        with safe_open(OUT/f"{mode}_additional.safetensors",framework="pt",device="cpu") as bundle:
            params = sum(bundle.get_tensor(key).numel() for key in bundle.keys())
            assert params == result["params"]["trained"]
            assert bundle.metadata()["base_revision"] == result["revision"]
