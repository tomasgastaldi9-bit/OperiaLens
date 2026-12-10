"""CPU MLP ranking with fold-local transforms and nested early stopping."""
import argparse
import gzip
import json
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from operia.advanced_features import load_advanced
from operia.dataset import write_json
from operia.features import load_tables, packed_json
from operia.logistic_metrics import candidate_metrics, group_candidates
from operia.model_protocol import grouped_folds
from operia.ranking_audit import ranking_metrics
from operia.ranking_experiment import policy_table, rule_choices
from operia.train_logistic import partition, prepare
from operia.tree_experiment import geometry_design

BASE = "17b55a27fe35a05aa17a904ff946a026c641e773"
OUT = Path("reports/session08")
SEED = 800
MAX_EPOCHS = 28
PATIENCE = 5
BCE_BATCH = 256
PAIR_BATCH = 32


@dataclass(frozen=True)
class Config:
    hidden: tuple[int, ...]
    rate: float = .001
    decay: float = .0001
    dropout: float = 0.


GRID = (Config((32,)), Config((64,)), Config((64, 32)), Config((64, 32), .003, .001, .15))


def archive(path, compressed=False):
    blob = subprocess.check_output(["git", "show", f"{BASE}:reports/session07/{path}"])
    return json.loads(gzip.decompress(blob) if compressed else blob)


class MLP(nn.Module):
    def __init__(self, inputs, config):
        super().__init__()
        layers = []
        for width in config.hidden:
            layer = nn.Linear(inputs, width)
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
            layers += [layer, nn.ReLU(), nn.Dropout(config.dropout)]
            inputs = width
        output = nn.Linear(inputs, 1)
        nn.init.xavier_normal_(output.weight)
        nn.init.zeros_(output.bias)
        self.layers = nn.Sequential(*layers, output)

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def pair_groups(table):
    """All labeled positive-negative pairs within each page/field."""
    groups = defaultdict(lambda: ([], []))
    for i, (meta, label) in enumerate(zip(table["metadata"], table["y"], strict=True)):
        if label in (0, 1):
            groups[meta["image_id"], meta["field"]][label].append(i)
    result = []
    for negative, positive in groups.values():
        if negative and positive:
            result.append((np.repeat(positive, len(negative)), np.tile(negative, len(positive))))
    return result


def batches(table, objective):
    if objective == "bce":
        return np.flatnonzero(np.asarray(table["y"]) >= 0)
    if objective == "pairwise":
        return pair_groups(table)
    raise ValueError(objective)


def run_epoch(model, x, y, data, objective, optimizer=None, rng=None):
    model.train(optimizer is not None)
    order = rng.permutation(len(data)) if rng is not None else np.arange(len(data))
    step = BCE_BATCH if objective == "bce" else PAIR_BATCH
    total = 0.
    if not len(order):
        raise ValueError("No eligible examples for objective")
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(order), step):
            batch = order[start:start+step]
            if objective == "bce":
                idx = data[batch]
                loss = nn.functional.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
            else:
                positive, negative = zip(*(data[i] for i in batch), strict=True)
                sizes = [len(p) for p in positive]
                indices, inverse = np.unique(np.concatenate((*positive, *negative)), return_inverse=True)
                scores = model(x[indices])
                pi, ni = np.split(inverse, [sum(sizes)])
                weights = torch.as_tensor(np.repeat(1/np.asarray(sizes, dtype=np.float32), sizes))
                loss = (nn.functional.softplus(scores[ni]-scores[pi])*weights).sum()/len(batch)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += loss.item()*len(batch)
    return total/len(order)


def fit_network(x, table, objective, config, seed, *, x_stop=None, stop=None, epochs=MAX_EPOCHS):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.as_tensor(x, dtype=torch.float32)
    y = torch.as_tensor(table["y"], dtype=torch.float32)
    train_batches = batches(table, objective)
    start = perf_counter()
    model = MLP(x.shape[1], config)
    with torch.no_grad():
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.rate, weight_decay=config.decay)
    if stop is not None:
        xv = torch.as_tensor(x_stop, dtype=torch.float32)
        yv = torch.as_tensor(stop["y"], dtype=torch.float32)
        stop_batches = batches(stop, objective)
    history, best, best_epoch = [], float("inf"), epochs
    for epoch in range(1, epochs+1):
        loss = run_epoch(model, x, y, train_batches, objective, optimizer, rng)
        evaluate = run_epoch(model, xv, yv, stop_batches, objective) if stop is not None else None
        if not np.isfinite(loss) or (evaluate is not None and not np.isfinite(evaluate)):
            raise FloatingPointError("Nonfinite MLP loss")
        history.append(dict(epoch=epoch, fit=loss, inner_stop=evaluate))
        if stop is not None:
            if evaluate < best-1e-4:
                best, best_epoch = evaluate, epoch
            if epoch-best_epoch >= PATIENCE:
                break
    model.eval()
    with torch.inference_mode():
        center = float(model(x[y >= 0]).mean()) if objective == "pairwise" else 0.
    return model, center, dict(seed=seed, chosen_epoch=best_epoch, epochs_run=len(history),
                                stopped_early=len(history) < epochs, history=history,
                                fit_seconds=perf_counter()-start, fit_units=len(train_batches),
                                stop_units=len(stop_batches) if stop is not None else None,
                                finite=True)


def score(model, x, center):
    model.eval()
    with torch.inference_mode():
        return torch.sigmoid(model(torch.as_tensor(x, dtype=torch.float32))-center).numpy()


def inputs(fit, held, train_geometry, held_geometry):
    transformer, names, mask, xf, xh = prepare(fit, held, False)
    xf, xh, numeric = geometry_design("geometry", xf, xh, train_geometry, held_geometry, np.asarray(fit["y"]))
    return xf, xh, dict(legacy=asdict(transformer), legacy_mask=mask.tolist(), legacy_columns=names, numeric=numeric)


def inner_split(families, seed):
    ids = np.array(sorted(families))
    shuffled = np.random.default_rng(seed).permutation(ids)
    size = max(1, round(.2*len(ids)))
    return set(shuffled[size:].tolist()), set(shuffled[:size].tolist())


def cross_validate(train, geometry, objective):
    result = np.full((len(GRID), len(train["y"])), np.nan)
    logs = [[] for _ in GRID]
    folds = grouped_folds(train["documents"], folds=5, seed=6)
    for number, (fi, hi) in enumerate(folds):
        outer_fit = {train["documents"][i]["family"] for i in fi}
        outer_held = {train["documents"][i]["family"] for i in hi}
        inner_fit, inner_held = inner_split(outer_fit, SEED+number)
        assert not outer_fit & outer_held and not inner_fit & inner_held
        stop_fit, fidx = partition(train, inner_fit)
        stop_held, hidx = partition(train, inner_held)
        xs, xe, _ = inputs(stop_fit, stop_held, geometry[fidx], geometry[hidx])
        refit, ridx = partition(train, outer_fit)
        held, oidx = partition(train, outer_held)
        xf, xh, _ = inputs(refit, held, geometry[ridx], geometry[oidx])
        for i, config in enumerate(GRID):
            seed = SEED+100*number+i
            _, _, stop = fit_network(xs, stop_fit, objective, config, seed, x_stop=xe, stop=stop_held)
            model, center, retrained = fit_network(xf, refit, objective, config, seed+5000, epochs=stop["chosen_epoch"])
            assert np.isnan(result[i, oidx]).all()
            result[i, oidx] = score(model, xh, center)
            logs[i].append(dict(fold=number, inner_fit=sorted(inner_fit), inner_stop=sorted(inner_held),
                                outer_fit=sorted(outer_fit), outer_held=sorted(outer_held),
                                held_documents=len(held["documents"]), stopping=stop, refit=retrained))
    assert np.isfinite(result).all()
    records = []
    rules = rule_choices(train)
    for i, (config, scores) in enumerate(zip(GRID, result, strict=True)):
        rank = group_candidates(train["metadata"], scores)
        policy, trials = policy_table(rank, train)
        fallback, fallback_trials = policy_table(rank, train, rules)
        records.append(dict(index=i, objective=objective, config=asdict(config), policy=policy, trials=trials,
                             fallback=fallback, fallback_trials=fallback_trials,
                             candidate=candidate_metrics(np.asarray(train["y"]), scores),
                             ranking=ranking_metrics(train, rank), folds=logs[i]))
    write_json(OUT / f"{objective}_training.json", dict(source=BASE, seed=SEED, max_epochs=MAX_EPOCHS,
               patience=PATIENCE, minimum_delta=.0001, torch_version=str(torch.__version__), device="cpu",
               batches={"candidates": BCE_BATCH, "groups": PAIR_BATCH},
               settings=[asdict(config) for config in GRID], runs=records))
    packed_json(OUT / f"{objective}_oof.json.gz", result.tolist())


def configure_cpu():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def run(objective):
    configure_cpu()
    tables = load_tables()
    assert sum(len(t["y"]) for t in tables.values()) == 18073
    OUT.mkdir(parents=True, exist_ok=True)
    cross_validate(tables["train"], load_advanced(tables)["train"], objective)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("objective", choices=("bce", "pairwise"))
    run(parser.parse_args().objective)
