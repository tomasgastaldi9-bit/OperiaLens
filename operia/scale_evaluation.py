"""Train-only shadow gate, descriptive development and sealed test evaluation."""
import argparse
import gzip
import json
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from operia.audit_ocr import aggregate
from operia.dataset import FIELDS,digest,write_json
from operia.features import packed_json
from operia.recovery_experiment import (changes,deduplicate,evidence,fallback_score,gated,metric_rows,
                                        reachable,select,union_decision)
from operia.scale_dataset import OUT,manifest,seal_check
from operia.scale_models import ART,decisions,load_split,scores_and_answers
from operia.scale_ocr import CACHE,observed

FALLBACK_MODES=("agreement","exact","deterministic")


def views(refs,pred,pools,quality):
    result=metric_rows(refs,pred,pools)
    for grouping in ("family","quality"):
        groups=defaultdict(list)
        for r in refs:
            key=str(r["family"]) if grouping=="family" else (
                "below_training_profile_median" if r["laplacian"]<quality[r["profile"]] else "at_or_above_training_profile_median")
            groups[key].append(r)
        for key,records in groups.items():
            split=records[0]["split"]
            result[f"{split}/{grouping}/{key}"]=metric_rows(records,pred,pools)[split]
    return result


def shadow(split,table,pools,primary,policy):
    records=manifest(split)
    by_id={r["id"]:r for r in table["documents"]}
    pp=observed("paddle",split,records)
    paddle={p["id"]:p["candidates"] for p in pp}
    selected={key:select(items) for key,items in paddle.items()}
    paired=[by_id[p["id"]] for p in pp]
    union={key:deduplicate([*pools[key],*paddle[key]]) for key in paddle}
    combined={key:union_decision(select(pools[key]),selected[key]) for key in paddle}
    additions=gated(policy,paired,primary,selected,pools)
    fallback={r["id"]:{**primary.get(r["id"],{}),**additions.get(r["id"],{})} for r in paired}
    result=dict(primary=metric_rows(paired,primary,pools),paddle=metric_rows(paired,selected,paddle),
                union=metric_rows(paired,combined,union),fallback=metric_rows(paired,fallback,union))
    recovered=[dict(id=r["id"],family=r["family"],original=r["original"],profile=r["profile"],field=f)
               for r in paired for f in FIELDS if reachable(union[r["id"]],r,f) and not reachable(pools[r["id"]],r,f)]
    deltas=changes(paired,primary,dict(paddle=selected,union=combined,fallback=fallback))
    return dict(methods=result,paddle_pages=pp,paired=paired,proposals=paddle,union=union,
                decisions=selected,additions=fallback_score(paired,additions),recovered=recovered,changes=deltas)


def gate(train,pools):
    policy=json.loads((ART/"policies.json").read_text())["logistic"]["policy"]
    score=np.asarray(json.loads(gzip.decompress((OUT/"development_oof.json.gz").read_bytes()))["logistic"])
    primary=decisions(train,score,policy,True)
    pp=observed("paddle","train",manifest("train"))
    pred={p["id"]:select(p["candidates"]) for p in pp}
    paired=[r for r in train["documents"] if r["id"] in pred]
    trials={}
    for name in FALLBACK_MODES:
        additions=gated(name,paired,primary,pred,pools)
        stats=fallback_score(paired,additions)
        families={r["family"] for r in paired if additions.get(r["id"])}
        trials[name]={**stats,"families":len(families)}
    eligible=[k for k,v in trials.items() if v["answers"]>=12 and v["families"]>=4 and v["precision"]>=.95]
    selected=max(eligible,key=lambda k:(trials[k]["correct"],trials[k]["precision"])) if eligible else "off"
    quality={k:float(np.median([r["laplacian"] for r in train["documents"] if r["profile"]==k]))
             for k in sorted({r["profile"] for r in train["documents"]})}
    write_json(ART/"shadow_policy.json",dict(selected=selected,trials=trials,criterion=dict(min_additions=12,
                min_families=4,precision=.95),quality_training_medians=quality,
                primary="retrained logistic OOF for policy qualification"))
    return selected,quality


def bootstrap(records,first,second,*,candidate=False,pools_a=None,pools_b=None):
    """Paired percentile sensitivity intervals, clustered by family or original."""
    measurements={}
    for cluster in ("family","original"):
        groups=defaultdict(lambda:np.zeros((2,3),dtype=int))
        for r in records:
            values=groups[r[cluster]]
            for row,pred,pools in ((0,first,pools_a),(1,second,pools_b)):
                for field,truth in r["values"].items():
                    proposed=pred.get(r["id"],{}).get(field)
                    hit=reachable(pools[r["id"]],r,field) if candidate else evidence(proposed,r,field)
                    values[row]+=np.array([hit,proposed is not None,truth is not None])
        samples=np.stack(list(groups.values()))
        rng=np.random.default_rng(1101)
        drawn=rng.integers(len(samples),size=(1000,len(samples)))
        summary=samples[drawn].sum(1)
        if candidate:
            rate=lambda values: values[...,0]/np.maximum(values[...,2],1)
        else:
            rate=lambda values: 2*values[...,0]/np.maximum(values[...,1]+values[...,2],1)
        difference=rate(summary[:,1])-rate(summary[:,0])
        overall=rate(samples.sum(0))
        measurements[cluster]=dict(clusters=len(samples),draws=1000,difference=float(overall[1]-overall[0]),
                interval=np.quantile(difference,[.025,.975]).tolist())
    return measurements


def ocr_metrics(rows,refs):
    bins=defaultdict(list)
    for row in rows:
        r=refs[row["id"]]
        for order,metric in row["ocr_scores"].items():
            for group in ("overall",r["profile"],f'family/{r["family"]}'):
                bins[f"{order}/{group}"].append(metric)
    return {key:aggregate(data) for key,data in bins.items()}


def resource_summary():
    result={}
    for path in sorted(CACHE.glob("*.json.gz")):
        data=json.loads(gzip.decompress(path.read_bytes()))
        key=f'{data["engine"]}/{data["split"]}'
        current=result.setdefault(key,defaultdict(float))
        for k,v in data["resources"].items():
            current[k]=max(current[k],v)
    return result


def evaluate(split):
    table,geom,pools,pages=load_split(split)
    with threadpool_limits(limits=1):
        predictions,head_ms=scores_and_answers(table,geom)
    params=json.loads((ART/"shadow_policy.json").read_text())
    pp=shadow(split,table,pools,predictions["logistic"],params["selected"])
    refs={r["id"]:r for r in table["documents"]}
    paired={r["id"] for r in pp["paired"]}
    results={name:views(table["documents"],decision,pools,params["quality_training_medians"])
             for name,decision in predictions.items()}
    pp_ocr=pp.pop("paddle_pages")
    pp_paired=pp.pop("paired")
    union=pp.pop("union")
    proposals=pp.pop("proposals")
    pp_decisions=pp.pop("decisions")
    intervals={}
    if split=="test":
        intervals=dict(retrained_minus_historic_evidence_f1=bootstrap(table["documents"],predictions["historic_hybrid"],predictions["logistic"]),
                      union_minus_primary_candidate_recall=bootstrap(pp_paired,{}, {},candidate=True,pools_a=pools,pools_b=union))
    write_json(OUT/f"evaluation_{split}.json",dict(split=split,pages=len(pages),methods=results,
        shadow=pp,ocr=dict(tesseract=ocr_metrics(pages,refs),
                          tesseract_paired=ocr_metrics([p for p in pages if p["id"] in paired],refs),
                          paddle=ocr_metrics(pp_ocr,refs)),
        resources=resource_summary(),latency=dict(tesseract_median_ocr_and_candidates_ms=median(p["full_ms"] for p in pages),
            paddle_paired_median_ocr_and_candidates_ms=median(p["full_ms"] for p in pp_ocr),head_batch_ms=head_ms,
            tesseract_pipeline_amortized_ms={m:(sum(p["full_ms"] for p in pages)+ms)/len(pages) for m,ms in head_ms.items()}),
        intervals=intervals))
    packed_json(OUT/f"selections_{split}.json.gz",dict(models=predictions,paddle=pp_decisions,union_candidates=union))


def seal():
    paths=[OUT/"PROTOCOL.md",OUT/"baseline_freeze.json",OUT/"manifest_train.json.gz",OUT/"manifest_validation.json.gz",
           OUT/"development_oof.json.gz",OUT/"evaluation_validation.json",OUT/"learning_curves.json",
           *sorted(ART.glob("*")), *sorted(CACHE.glob("*.json.gz")),
           Path("operia/scale_dataset.py"),Path("operia/scale_ocr.py"),Path("operia/scale_models.py"),
           Path("operia/scale_evaluation.py"),Path("uv.lock"),Path("runtimes/paddle/uv.lock"),
           Path("runtimes/paddle/ocr_runner.py"),
           *[Path(f"operia/{name}.py") for name in (
                 "ocr","features","layoutlm_experiment","model_protocol","train_logistic","ranking_experiment",
                 "logistic_metrics","tree_experiment","dataset","audit_dataset","pilot","extraction")]]
    baseline=json.loads((OUT/"baseline_freeze.json").read_text())["files"]
    paths=list(dict.fromkeys([*paths,*map(Path,baseline)]))
    assert not (OUT/"manifest_test.json.gz").exists()
    write_json(OUT/"seal.json",dict(stage="before test generation",test_families=list(range(24,30)),
                                    files={str(p):digest(p) for p in paths}))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("development","seal","test"))
    p.add_argument("--seal")
    a=p.parse_args()
    if a.phase=="development":
        table,_,pools,_=load_split("train")
        gate(table,pools)
        evaluate("validation")
    elif a.phase=="seal":
        seal()
    else:
        seal_check(a.seal)
        evaluate("test")


if __name__=="__main__":
    main()
