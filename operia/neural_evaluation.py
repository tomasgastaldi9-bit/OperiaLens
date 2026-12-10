"""Freeze training-selected neural policies and describe the reused validation split."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from operia.advanced_features import COLUMNS, load_advanced, transform_numeric
from operia.dataset import write_json
from operia.features import Transformer, load_tables, packed_json
from operia.logistic_metrics import DocumentEvaluation, group_candidates
from operia.neural_training import (BASE, OUT, SEED, Config, MLP, archive, configure_cpu, fit_network, inputs, score)
from operia.ranking_audit import amount_confusions, ranking_metrics
from operia.ranking_experiment import choices, delta, match, risk_curve, rule_choices
from operia.tree_experiment import candidate_slices

OBJECTIVES = ("bce", "pairwise")
REFERENCES = ("rules", "geometry", "interactions_no_arithmetic", "hybrid", "xgboost_original", "nonlinear_hybrid")


def restore_inputs(raw, geometry, transform):
    original = Transformer(**transform["legacy"]).transform(raw)[:, transform["legacy_mask"]]
    numeric = transform["numeric"]
    columns = [COLUMNS.index(name) for name in numeric["columns"]]
    stats = tuple(np.asarray(numeric[key]) for key in ("medians", "means", "scales"))
    return np.column_stack((original, transform_numeric(geometry[:, columns], stats)))


def restore_model(entry, output=OUT):
    model = MLP(entry["inputs"], Config(**entry["config"]))
    model.load_state_dict(torch.load(Path(output) / entry["weights"], map_location="cpu", weights_only=True))
    return model


def policies(runs):
    solo = max(runs, key=lambda r: (r["policy"]["value_f1"], r["policy"]["evidence_f1"], -r["index"]))
    hybrid = max(runs, key=lambda r: (r["fallback"]["evidence_correct"], r["fallback"]["precision"],
                                     r["policy"]["value_f1"], -r["index"]))
    return solo, hybrid


def final_fit(run, xf, xv, table, objective):
    config = Config(**run["config"])
    epochs = int(np.median([r["stopping"]["chosen_epoch"] for r in run["folds"]]))
    model, center, fit = fit_network(xf, table, objective, config, SEED+10000+run["index"], epochs=epochs)
    weights = f"{objective}_{run['index']}.pt"
    torch.save(model.state_dict(), OUT / weights)
    elapsed = []
    for _ in range(9):
        start = perf_counter()
        score(model, xv, center)
        elapsed.append((perf_counter()-start)*1000)
    value = score(model, xv, center)
    info = dict(objective=objective, config=run["config"], inputs=xf.shape[1], weights=weights, center=center,
                parameters=sum(p.numel() for p in model.parameters()), size_bytes=(OUT/weights).stat().st_size,
                median_inference_ms=float(np.median(elapsed)), p95_inference_ms=float(np.quantile(elapsed, .95)),
                batch_candidates=len(xv), **fit)
    restored = restore_model(info)
    np.testing.assert_array_equal(value, score(restored, xv, center))
    return info, value


def evaluate():
    configure_cpu()
    tables = load_tables()
    train, val = tables["train"], tables["validation"]
    geometry = load_advanced(tables)
    xf, xv, transform = inputs(train, val, geometry["train"], geometry["validation"])
    np.testing.assert_allclose(xv, restore_inputs(val["raw"], geometry["validation"], transform))
    write_json(OUT / "transformer.json", transform)
    old = archive("diagnostic_validation.json")["methods"]
    old_scores = archive("diagnostic_predictions.json.gz", True)["documents"]
    old_curves = archive("risk_coverage.json.gz", True)
    summary = {name: old[name] for name in REFERENCES}
    predictions = {name: old_scores[name] for name in REFERENCES}
    curves = {name: old_curves[name] for name in REFERENCES}
    rules = rule_choices(val)
    evaluator = DocumentEvaluation(val)
    baseline = old["rules"]["document"]["overall"]
    models, saved_scores = {}, {}
    selected_policies = {}
    for objective in OBJECTIVES:
        grid = json.loads((OUT / f"{objective}_training.json").read_text())["runs"]
        solo, hybrid = policies(grid)
        selected_policies[objective] = dict(solo=solo["index"], solo_policy=solo["policy"],
                                            fallback=hybrid["index"], fallback_policy=hybrid["fallback"])
        for use_hybrid, run in ((False, solo), (True, hybrid)):
            key = f"{objective}:{run['index']}"
            if key not in models:
                models[key], saved_scores[key] = final_fit(run, xf, xv, train, objective)
            values = saved_scores[key]
            ranking = group_candidates(val["metadata"], values)
            mode = "hybrid" if use_hybrid else "standalone"
            name = f"{objective}_{mode}"
            policy = run["fallback"] if use_hybrid else run["policy"]
            selected = choices(ranking, policy)
            if use_hybrid:
                selected.update(rules)
                assert all(selected[key] == entry for key, entry in rules.items())
            final = {key: [entry] for key,entry in selected.items()}
            document, predictions[name] = evaluator.evaluate(final, 0, 0, details=True)
            curves[name] = risk_curve(val, ranking, rules if use_hybrid else None)
            summary[name] = dict(document=document,
                                 ranking=ranking_metrics(val, final if use_hybrid else ranking),
                                 scorer_ranking=ranking_metrics(val, ranking),
                                 candidate_by_slice=candidate_slices(val, values),
                                 matched=match(curves[name], baseline), changes=delta(selected, rules, val["y"]),
                                 errors=amount_confusions(val, predictions[name]), model=key,
                                 policy=policy)
    assert all(r["document"]["overall"]["slots"] == 700 and r["document"]["overall"]["evidence_reachable"] == 497
               for r in summary.values())
    write_json(OUT / "models.json", dict(source=BASE, policies=selected_policies, models=models))
    write_json(OUT / "diagnostic_validation.json", dict(source=BASE, meaning="reused validation; descriptive only",
                                                     methods=summary))
    packed_json(OUT / "diagnostic_curves.json.gz", curves)
    packed_json(OUT / "diagnostic_predictions.json.gz", dict(
        documents=predictions, model_scores={key: values.tolist() for key, values in saved_scores.items()}))


if __name__ == "__main__":
    evaluate()
