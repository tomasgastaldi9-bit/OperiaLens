"""Grouped development fits and frozen V3 field selection."""
import json
from collections import defaultdict
from dataclasses import asdict
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from operia.advanced_features import COLUMNS,derive,transform_numeric
from operia.dataset import FIELDS,write_json
from operia.features import Transformer,feature_rows,packed_json
from operia.layoutlm_experiment import manual_matrices
from operia.logistic_metrics import group_candidates
from operia.logistic_numpy import sigmoid
from operia.model_protocol import grouped_folds
from operia.ranking_experiment import choices,policy_table,rule_choices
from operia.recovery_audit import archive
from operia.recovery_experiment import evidence,metric_rows,proposal
from operia.scale_dataset import OUT,manifest
from operia.scale_ocr import cohort,observed
from operia.train_logistic import fit_model,prepare
from operia.tree_experiment import make_model

ART=OUT/"frozen_models"
METHODS=("logistic","xgboost","forest")


def load_split(split):
    records=manifest(split)
    by_id={r["id"]:r for r in cohort(records,"tesseract",split)}
    pages=observed("tesseract",split,records)
    table=dict(split=split,raw=[],y=[],metadata=[],documents=list(by_id.values()))
    matrix=[]
    pools={}
    for p in pages:
        ref=by_id[p["id"]]
        c=p["candidates"]
        pools[p["id"]]=[proposal(row,"tesseract") for row in c]
        plain=[dict(field=r["field"],value=r["value"],corrected_box=r["corrected_box"],
                    confidence=r["features"]["mean_confidence"]) for r in c]
        for i,(row,raw,new) in enumerate(zip(c,feature_rows(p),derive(p["ocr"]["tokens"],plain),strict=True)):
            field=row["field"]
            table["raw"].append(raw)
            table["y"].append(-1 if ref["values"][field] is None else int(evidence(row,ref,field)))
            table["metadata"].append(dict(image_id=p["id"],field=field,value=row["value"],box=row["box"],
                rule_rejection=row["rule_rejection"],candidate_index=i,family=ref["family"],original=ref["original"],profile=ref["profile"]))
            matrix.append([np.nan if new[k] is None else new[k] for k in COLUMNS])
    assert len(table["raw"])==len(table["y"])
    return table,np.asarray(matrix),pools,pages


def subset(table,families,limit=None):
    docs=[r for r in table["documents"] if r["family"] in families and (limit is None or r["slot"]<limit)]
    ids={r["id"] for r in docs}
    idx=np.array([i for i,r in enumerate(table["metadata"]) if r["image_id"] in ids],int)
    output={key:[table[key][i] for i in idx] for key in ("raw","y","metadata")}
    return dict(output,split=table["split"],documents=docs),idx


def matrix(method,fit,held,gf,gh):
    if method=="logistic":
        return manual_matrices(fit,held,gf,gh)
    transformer,names,mask,xf,xh=prepare(fit,held,False)
    return xf,xh,dict(legacy=asdict(transformer),mask=mask.tolist(),legacy_columns=names)


def restore(table,geom,params):
    base=Transformer(**params["legacy"]).transform(table["raw"])[:,params["mask"]].astype(np.float64)
    if "geometry" not in params:
        return base
    g=params["geometry"]
    cols=[COLUMNS.index(key) for key in g["columns"]]
    return np.column_stack((base,transform_numeric(geom[:,cols],tuple(np.asarray(g[k]) for k in ("medians","means","scales")))))


def fit_method(method,xf,labels):
    y=np.asarray(labels)
    start=perf_counter()
    if method=="logistic":
        model,info=fit_model(xf,y,.3,False)
        return model,info
    model=make_model(method,1)
    model.fit(xf[y>=0],y[y>=0])
    return model,dict(train_seconds=perf_counter()-start,parameters=model.get_params())


def policy(method,table,score):
    ranking=group_candidates(table["metadata"],score)
    return policy_table(ranking,table,None if method=="xgboost" else rule_choices(table))[0]


def decisions(table,score,setting,hybrid):
    ranking=group_candidates(table["metadata"],score)
    selected=choices(ranking,setting)
    if hybrid:
        selected.update(rule_choices(table))
    out=defaultdict(dict)
    for (image,field),(_,i,value) in selected.items():
        m=table["metadata"][i]
        out[image][field]=dict(value=value,box=m["box"],engine="tesseract")
    return dict(out)


def historical(table,geom):
    archived=archive("session06b/models.json")
    chosen=archive("session06b/training_grid.json")["hybrid"]
    head=archived["fits"][chosen["name"]]
    params=dict(legacy=archived["legacy_transformer"],mask=archived["legacy_mask"],geometry=head["numeric"])
    start=perf_counter()
    score=sigmoid(restore(table,geom,params)@np.asarray(head["coefficients"])+head["intercept"])
    return decisions(table,score,chosen["policy"],True),(perf_counter()-start)*1000


def scores_and_answers(table,geom,include_scores=False):
    outputs,ms={},{}
    outputs["historic_hybrid"],ms["historic_hybrid"]=historical(table,geom)
    configs=json.loads((ART/"policies.json").read_text())
    for method in METHODS:
        model=joblib.load(ART/f"{method}.joblib")
        params=json.loads((ART/f"{method}_transform.json").read_text())
        start=perf_counter()
        scores=model.predict_proba(restore(table,geom,params))[:,1]
        outputs[method]=decisions(table,scores,configs[method]["policy"],method!="xgboost")
        ms[method]=(perf_counter()-start)*1000
    return outputs,ms


def run():
    ART.mkdir(parents=True,exist_ok=True)
    train,geometry,_,_=load_split("train")
    val,vg,_,_=load_split("validation")
    predictions={m:np.full(len(train["y"]),np.nan) for m in METHODS}
    logs=defaultdict(list)
    with threadpool_limits(limits=1):
        for fold,(fi,hi) in enumerate(grouped_folds(train["documents"],5,seed=6)):
            ff={train["documents"][i]["family"] for i in fi}
            hf={train["documents"][i]["family"] for i in hi}
            assert not ff&hf
            fit,fidx=subset(train,ff)
            held,hidx=subset(train,hf)
            for method in METHODS:
                xf,xh,_=matrix(method,fit,held,geometry[fidx],geometry[hidx])
                model,info=fit_method(method,xf,fit["y"])
                assert np.isnan(predictions[method][hidx]).all()
                predictions[method][hidx]=model.predict_proba(xh)[:,1]
                logs[method].append(dict(fold=fold,fit_families=sorted(ff),held_families=sorted(hf),
                                         held_pages=len(held["documents"]),**info))
        config={}
        for method in METHODS:
            score=predictions[method]
            assert np.isfinite(score).all()
            selected=policy(method,train,score)
            xf,xv,trans=matrix(method,train,val,geometry,vg)
            model,info=fit_method(method,xf,train["y"])
            joblib.dump(model,ART/f"{method}.joblib",compress=3)
            write_json(ART/f"{method}_transform.json",trans)
            np.testing.assert_allclose(model.predict_proba(xv),model.predict_proba(restore(val,vg,trans)),atol=1e-12)
            config[method]=dict(policy=selected,fit=info,folds=logs[method])
        write_json(ART/"policies.json",config)
        packed_json(OUT/"development_oof.json.gz",{m:s.tolist() for m,s in predictions.items()})
        learning_curve(train,geometry,val,vg,predictions["logistic"])


def learning_curve(train,g,val,vg,score):
    standard=policy_table(group_candidates(train["metadata"],score),train)[0]
    rng=np.random.default_rng(1100)
    families=rng.permutation(sorted({d["family"] for d in train["documents"]})).tolist()
    groups=[]
    for count in (6,12,18):
        for each in (2,4):
            fit,idx=subset(train,set(families[:count]),each)
            xf,xv,_=matrix("logistic",fit,val,g[idx],vg)
            model,_=fit_method("logistic",xf,fit["y"])
            scores=model.predict_proba(xv)[:,1]
            predictions=decisions(val,scores,standard,False)
            out=metric_rows(val["documents"],predictions)["validation"]
            groups.append(dict(families=families[:count],originals=len({d["original"] for d in fit["documents"]}),
                each=each,policy=standard,macro_evidence_f1=out["macro_evidence_f1"],micro_evidence_f1=out["evidence"]["f1"],
                evidence_precision=out["evidence"]["precision"],evidence_recall=out["evidence"]["recall"]))
    write_json(OUT/"learning_curves.json",groups)


if __name__=="__main__":
    run()
