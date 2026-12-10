"""Fit bounded linear heads over cached document representations."""
import argparse
import gzip
import json
import resource
import subprocess
from dataclasses import asdict
from time import perf_counter

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from operia.dataset import write_json
from operia.features import load_tables, packed_json
from operia.layoutlm_checkpoint import OUT, PIN, checksum
from operia.layoutlm_embeddings import CACHE, corpus
from operia.logistic_metrics import DocumentEvaluation, candidate_metrics, group_candidates
from operia.model_protocol import grouped_folds
from operia.ranking_audit import ranking_metrics
from operia.ranking_experiment import choices, delta, match, policy_table, risk_curve, rule_choices
from operia.train_logistic import fit_model, partition, prepare
from operia.tree_experiment import candidate_slices, geometry_design

BASE = "fc36247ca1521723f20d346a51c28a4130ec74ac"
MODES = ("neutral", "layout", "combined")
GRID = (.03, .3)
REFERENCES = ("rules", "geometry", "hybrid", "xgboost_original", "nonlinear_hybrid", "bce_standalone", "bce_hybrid")


def references():
    blob = subprocess.check_output(["git", "show", f"{BASE}:reports/session08/diagnostic_validation.json"])
    previous = json.loads(blob)["methods"]
    for name in REFERENCES:
        assert previous[name]["document"]["overall"]["evidence_reachable"] == 497
    result = {name: previous[name] for name in REFERENCES}
    write_json(OUT/"frozen_comparators.json", dict(source=BASE, status="archived diagnostics", methods={
        name: {k:r[k] for k in ("document", "ranking", "candidate_by_slice") if k in r}
        for name,r in result.items()}))
    return result


def read_cache(tables):
    if not PIN.exists() or not (OUT/"embeddings.json").exists():
        raise FileNotFoundError("The verified LayoutLM embedding cache is unavailable")
    lock = json.loads(PIN.read_text())
    metadata = json.loads((OUT/"embeddings.json").read_text())
    if metadata["revision"] != lock["revision"]:
        raise ValueError("Cache revision does not match the official checkpoint pin")
    page_order = [r["id"] for r in corpus()]
    mapping = json.loads(gzip.decompress((OUT/"subword_mapping.json.gz").read_bytes()))
    if [r["id"] for r in mapping] != page_order:
        raise ValueError("Frozen page order changed")
    for split, table in tables.items():
        expected = [(r["image_id"],r["candidate_index"]) for r in table["metadata"]]
        observed = [(r["id"],i) for r in mapping if r["split"] == split for i,_ in enumerate(r["candidates"])]
        if expected != observed:
            raise ValueError("Cache/candidate row alignment changed")
    result = {}
    for split in tables:
        for mode in ("neutral", "layout"):
            file = CACHE/f"{split}_{mode}.npy"
            entry = metadata["cache"][file.name]
            if file.stat().st_size != entry["bytes"] or checksum(file) != entry["sha256"]:
                raise ValueError(f"Corrupt embedding cache: {file.name}")
            arr = np.load(file, allow_pickle=False)
            if len(arr) != len(tables[split]["y"]) or not np.isfinite(arr).all():
                raise ValueError(f"Invalid rows in embedding cache: {file.name}")
            result[split,mode] = arr
    return result, metadata


def manual_matrices(fit, held, fit_geometry, held_geometry):
    transformer, names, mask, xf, xh = prepare(fit, held, False)
    xf, xh, add = geometry_design("geometry", xf, xh, fit_geometry, held_geometry, np.asarray(fit["y"]))
    return xf, xh, dict(legacy=asdict(transformer), legacy_columns=names,
                        mask=mask.tolist(), geometry=add)


def encoded_matrices(xfit, xheld, yfit):
    scaler = StandardScaler().fit(xfit[yfit >= 0])
    return scaler.transform(xfit).astype(np.float64), scaler.transform(xheld).astype(np.float64), dict(
        embedding_mean=scaler.mean_.tolist(), embedding_scale=scaler.scale_.tolist())


def inputs(mode, raw, fit, held, y, manual_fit, manual_held):
    embedding = "layout" if mode == "combined" else mode
    xf, xh, transform = encoded_matrices(raw[embedding][fit], raw[embedding][held], y)
    if mode == "combined":
        return np.column_stack((xf,manual_fit)), np.column_stack((xh,manual_held)), transform
    return xf, xh, transform


def tune(train, cache, geometry):
    keys = [(mode,c) for mode in MODES for c in GRID]
    raw = {mode: cache["train",mode] for mode in ("neutral","layout")}
    oof = {key: np.full(len(train["y"]), np.nan) for key in keys}
    folds = {key: [] for key in keys}
    for fold, (fi, hi) in enumerate(grouped_folds(train["documents"], 5, seed=6)):
        families_fit = {train["documents"][i]["family"] for i in fi}
        families_held = {train["documents"][i]["family"] for i in hi}
        assert families_fit.isdisjoint(families_held)
        fit, fidx = partition(train, families_fit)
        held, hidx = partition(train, families_held)
        y = np.asarray(fit["y"])
        mf, mh, _ = manual_matrices(fit, held, geometry[fidx], geometry[hidx])
        for mode in MODES:
            xf, xh, _ = inputs(mode, raw, fidx, hidx, y, mf, mh)
            for c in GRID:
                model, info = fit_model(xf, y, c, False)
                assert np.isnan(oof[mode,c][hidx]).all()
                oof[mode,c][hidx] = model.predict_proba(xh)[:,1]
                folds[mode,c].append(dict(fold=fold, held_documents=len(held["documents"]),
                    fit_families=sorted(families_fit), held_families=sorted(families_held),
                    **{k:info[k] for k in ("steps","converged","train_seconds")}))
    rules = rule_choices(train)
    records = []
    for (mode,c), scores in oof.items():
        assert np.isfinite(scores).all()
        ranked = group_candidates(train["metadata"], scores)
        policy, trials = policy_table(ranked,train)
        hybrid, hybrid_trials = policy_table(ranked,train,rules)
        records.append(dict(mode=mode,c=c,policy=policy,hybrid=hybrid,trials=trials,hybrid_trials=hybrid_trials,
                            folds=folds[mode,c],candidate=candidate_metrics(np.asarray(train["y"]),scores),
                            ranking=ranking_metrics(train,ranked)))
    packed_json(OUT/"oof_scores.json.gz", {f"{mode}:{c}":scores.tolist() for (mode,c),scores in oof.items()})
    return records


def evaluate(tables, cache, geometry, records, encoder):
    train,val = tables["train"],tables["validation"]
    best = {mode:max((r for r in records if r["mode"]==mode), key=lambda r: (
        r["policy"]["value_f1"],r["policy"]["evidence_f1"],-r["c"])) for mode in MODES}
    hybrid = max(records, key=lambda r: (r["hybrid"]["evidence_correct"],r["hybrid"]["precision"],r["policy"]["value_f1"]))
    write_json(OUT/"training_grid.json",dict(source=BASE,revision=encoder["revision"],
               records=records,selected={mode: dict(c=r["c"],policy=r["policy"]) for mode,r in best.items()},
               hybrid=dict(mode=hybrid["mode"],c=hybrid["c"],policy=hybrid["hybrid"])))
    manual_start = perf_counter()
    mf,mv,manual = manual_matrices(train,val,geometry["train"],geometry["validation"])
    manual_prepare_ms = (perf_counter()-manual_start)*1000
    fitted, scores = {}, {}
    latency = {}
    page_ids = np.array([r["image_id"] for r in val["metadata"]])
    page_groups = {d["id"]: np.flatnonzero(page_ids == d["id"]) for d in val["documents"]}
    page_timings = {r["id"]:r for r in encoder["pages"] if r["split"] == "validation"}
    y = np.asarray(train["y"])
    for run in (*best.values(),hybrid):
        mode,c = run["mode"],run["c"]
        if (mode,c) in fitted:
            continue
        rep = "layout" if mode=="combined" else mode
        xf,xv,transformed = encoded_matrices(cache["train",rep],cache["validation",rep],y)
        if mode=="combined":
            xf,xv = np.column_stack((xf,mf)),np.column_stack((xv,mv))
            transformed["manual"] = manual
        model,info = fit_model(xf,y,c,False)
        scores[mode,c] = model.predict_proba(xv)[:,1]
        fitted[mode,c] = dict(c=c,mode=mode,transform=transformed,trainable_parameters=xf.shape[1]+1,**info)
        head_ms, pipeline_ms = [], []
        for page, indices in page_groups.items():
            start = perf_counter()
            if len(indices):
                data = cache["validation",rep][indices]
                x = ((data-transformed["embedding_mean"])/transformed["embedding_scale"]).astype(np.float64)
                if mode=="combined":
                    x = np.column_stack((x,mv[indices]))
                model.predict_proba(x)
            took = (perf_counter()-start)*1000
            head_ms.append(took)
            pipeline_ms.append(took+page_timings[page][f"{rep}_end_to_end_ms"])
        latency[f"{mode}:{c}"] = dict(head_median_ms=float(np.median(head_ms)),
            from_ocr_median_ms=float(np.median(pipeline_ms)),from_ocr_p95_ms=float(np.quantile(pipeline_ms,.95)),
            manual_preparation_ms=manual_prepare_ms if mode=="combined" else None)
    packed_json(OUT/"classifiers.json.gz",{f"{mode}:{c}":entry for (mode,c),entry in fitted.items()})
    reference = references()
    rules = rule_choices(val)
    validator=DocumentEvaluation(val)
    methods,curves,predictions = dict(reference),{},{}
    for name,run in (*best.items(),("hybrid",hybrid)):
        values = scores[run["mode"],run["c"]]
        ranked=group_candidates(val["metadata"],values)
        hybrid_mode = name=="hybrid"
        policy = run["hybrid"] if hybrid_mode else run["policy"]
        selected=choices(ranked,policy)
        if hybrid_mode:
            name="layoutlm_hybrid"
            selected.update(rules)
        final={k:[v] for k,v in selected.items()}
        document,predictions[name]=validator.evaluate(final,0,0,details=True)
        curves[name]=risk_curve(val,ranked,rules if hybrid_mode else None)
        methods[name]=dict(document=document,ranking=ranking_metrics(val,final if hybrid_mode else ranked),
            candidate_by_slice=candidate_slices(val,values),policy=policy,representation=run["mode"],
            changes=delta(selected,rules,val["y"]),matched=match(curves[name],reference["rules"]["document"]["overall"]))
    write_json(OUT/"diagnostic_validation.json",dict(source=BASE,revision=encoder["revision"],methods=methods,
        resources=dict(latency=latency,encoder_peak_rss_mib=encoder["peak_rss_mib"],
            head_process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            weights_bytes=json.loads(PIN.read_text())["files"][json.loads(PIN.read_text())["weight"]]["bytes"],
            compressed_heads_bytes=(OUT/"classifiers.json.gz").stat().st_size),
        meaning="reused validation; descriptive only"))
    packed_json(OUT/"diagnostic_curves.json.gz",curves)
    packed_json(OUT/"diagnostic_predictions.json.gz",dict(documents=predictions,
                       scores={f"{m}:{c}":values.tolist() for (m,c),values in scores.items()}))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--references-only",action="store_true")
    args=parser.parse_args()
    references()
    if args.references_only:
        return
    from operia.advanced_features import load_advanced
    tables=load_tables()
    cache,encoder=read_cache(tables)
    geometry=load_advanced(tables)
    with threadpool_limits(limits=1):
        records=tune(tables["train"],cache,geometry["train"])
        evaluate(tables,cache,geometry,records,encoder)


if __name__=="__main__":
    main()
