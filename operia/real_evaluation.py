"""Private real-invoice intake and paired evaluation over frozen inference."""
import argparse
import hashlib
import itertools
import json
import math
import re
import subprocess
from collections import Counter,defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator

from operia.audit_ocr import aggregate,metrics
from operia.dataset import FIELDS,SIZE,digest
from operia.invoice_inference import MODELS_ALLOWED,REPO,inference
from operia.invoice_io import DocumentError,bounded_bytes,image_page,pdf_page
from operia.logistic_metrics import prf
from operia.pilot import overlap
from operia.recovery_experiment import select

OUT=REPO/"reports/session12"
PRIVATE=REPO/"private"
MIN_SUPPORT={"answered":100,"null_slots":75,"suppliers":10,"families":10}
POLICY_GRID=(None,.75,.85,.95)


def wilson(hits,n):
    if not n:
        return [0.,1.]
    p=hits/n
    z=1.95996398454
    denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    radius=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [max(0.,center-radius),min(1.,center+radius)]


def guardrail(c,suppliers,families):
    precision=wilson(c.get("evidence_tp",0),c.get("accepted_answers",0))
    null=wilson(c.get("null_errors",0),c.get("null_slots",0))
    support=(c.get("accepted_answers",0)>=MIN_SUPPORT["answered"] and c.get("null_slots",0)>=MIN_SUPPORT["null_slots"]
             and suppliers>=MIN_SUPPORT["suppliers"] and families>=MIN_SUPPORT["families"])
    return dict(support=support,evidence_precision_wilson=precision,null_error_wilson=null,
                targets_demonstrated=support and precision[0]>=.95 and null[1]<=.05)


def private_path(path):
    path=Path(path).resolve()
    if not path.is_relative_to(PRIVATE.resolve()):
        raise ValueError("Real reference data and outputs must stay in the ignored private directory")
    return path


def perceptual(data):
    if data.startswith(b"%PDF-"):
        with pdf_page(data) as (im,_,_):
            square=np.asarray(im.resize((17,16)),dtype=int)
    else:
        square=np.asarray(image_page(data).resize((17,16)),dtype=int)
    return np.packbits(square[:,1:]>square[:,:-1]).tobytes().hex()


def verify_index(rows, adju):
    ids=set()
    identity=defaultdict(set)
    for r in rows:
        if r["id"] in ids:
            raise ValueError("Duplicate invoice ID")
        ids.add(r["id"])
        in_scope=r["language"]=="en" and r["currency"] in {"USD","EUR"}
        if (r["split"]!="ood")!=in_scope:
            raise ValueError("Language and currency do not match protocol partition")
        for key in ("supplier_group","family_group","original_group","duplicate_group","sha256"):
            identity[key,r[key]].add(r["split"])
    if any(len(group)>1 for group in identity.values()):
        raise ValueError("Invoice, supplier, family or duplicate crosses a partition")
    for x,y in itertools.combinations(rows,2):
        if x["split"]!=y["split"] and (int(x["perceptual_hash"],16)^int(y["perceptual_hash"],16)).bit_count()<=12:
            key=tuple(sorted((x["id"],y["id"])))
            if key not in adju:
                raise ValueError("Near duplicate crosses partitions without distinct-document adjudication")


def verify_document(r,root):
    validator=Draft202012Validator(json.loads((OUT/"annotation.schema.json").read_text()))
    validator.validate(r)
    path=(root/r["relative_path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Document path escapes private input directory")
    data=bounded_bytes(path)
    if hashlib.sha256(data).hexdigest()!=r["sha256"] or perceptual(data)!=r["perceptual_hash"]:
        raise ValueError("Document or perceptual hash mismatch")
    for name,item in r["fields"].items():
        v=item["value"]
        for x,y,right,bottom in item["evidence"]:
            if not 0<=x<right<=SIZE[0] or not 0<=y<bottom<=SIZE[1]:
                raise ValueError("Evidence outside coordinate frame")
        if v is None:
            continue
        if name in ("subtotal","tax","total") and not re.fullmatch(r"-?\d+\.\d{2}",v):
            raise ValueError("Reference amounts require a normalized decimal string")
        if name=="date" and date.fromisoformat(v).isoformat()!=v:
            raise ValueError("Reference date requires ISO format")
        if name=="currency" and v!=r["currency"]:
            raise ValueError("Currency annotation and scope differ")
    return data


def evaluate_field(r, output, pool, min_score=None):
    state=r["status"]
    v=output["value"]
    if v is not None and min_score is not None and output["confidence"] is not None and output["confidence"]<min_score:
        v=None
    if state=="illegible":
        return Counter(illegible=1,illegible_answers=v is not None,slots=1,answered=v is not None)
    if state!="present":
        return Counter(null_slots=1,null_errors=v is not None,slots=1,answered=v is not None,
                       scored=1,value_correct=v is None,evidence_correct=v is None)
    truth=r["value"]
    x=output["evidence_box"]
    value_correct=v==truth
    grounded=value_correct and x is not None and any(overlap(x,y) for y in r["evidence"])
    reachable=any(p["value"]==truth and p["box"] is not None
                  and any(overlap(p["box"],y) for y in r["evidence"]) for p in pool)
    return Counter(slots=1,scored=1,expected=1,answered=v is not None,reachable=reachable,
                   value_correct=value_correct,evidence_correct=grounded,value_tp=value_correct,evidence_tp=grounded)


def summary(examples,threshold=None,union=False):
    groups=defaultdict(Counter)
    support={"suppliers":set(),"families":set()}
    errors=defaultdict(Counter)
    for row,event in examples:
        support["suppliers"].add(row["supplier_group"])
        support["families"].add(row["family_group"])
        groups_for_page=("overall",f'supplier/{row["supplier_group"]}',f'family/{row["family_group"]}',
                         f'kind/{event["document_kind"]}',f'route/{event["route"]}')
        exact_value=exact_evidence=True
        exact_eligible=True
        pool=event["candidates"]
        if union and event.get("shadow"):
            pool=[witness for p in event["shadow"]["union"] for witness in p["witnesses"]]
        for name,truth in row["fields"].items():
            output=event["fields"][name]
            candidates=[p for p in pool if p["field"]==name]
            fs=evaluate_field(truth,output,candidates,threshold)
            if truth["status"]!="illegible":
                fs["accepted_answers"]=fs["answered"]
            else:
                exact_eligible=False
            exact_value &= bool(fs["value_correct"])
            exact_evidence &= bool(fs["evidence_correct"])
            for group in (*groups_for_page,f"field/{name}",f'legibility/{truth["legibility"]}'):
                groups[group].update(fs)
            if truth["status"]=="present" and not fs["evidence_tp"]:
                if fs["reachable"]:
                    errors[name]["selection_or_abstention"]+=1
                elif any(p["value"]==truth["value"] for p in candidates):
                    errors[name]["association"]+=1
                elif event.get("ocr_text") and truth["value"].casefold() in event["ocr_text"].casefold():
                    errors[name]["normalization_or_proposal"]+=1
                else:
                    errors[name]["recognition_or_segmentation"]+=1
        for group in groups_for_page:
            groups[group].update(pages=1,exact_eligible=exact_eligible,
                  exact_value=exact_eligible and exact_value,exact_evidence=exact_eligible and exact_evidence)
    result={}
    for key,c in groups.items():
        result[key]=dict(c, value=prf(c["value_tp"],c["accepted_answers"],c["expected"]),
            evidence=prf(c["evidence_tp"],c["accepted_answers"],c["expected"]),
            candidate_recall=c["reachable"]/max(1,c["expected"]),value_accuracy=c["value_correct"]/max(1,c["scored"]),
            evidence_accuracy=c["evidence_correct"]/max(1,c["scored"]),coverage=c["answered"]/max(1,c["slots"]),
            abstentions=c["slots"]-c["answered"])
    c=groups["overall"]
    supporters={k:len(v) for k,v in support.items()}
    transcribed=[metrics(row["transcript"],event["ocr_text"]) for row,event in examples if row.get("transcript")]
    return dict(slices=result,head_threshold=threshold,error_witnesses=errors,support=supporters,
                macro_f1={kind:sum(result.get(f"field/{f}",{}).get(kind,{}).get("f1",0) for f in FIELDS)/len(FIELDS)
                          for kind in ("value","evidence")},
                guardrail=guardrail(c,**supporters),ocr=aggregate(transcribed) if transcribed else None,
                full_latency_ms=float(np.median([event["latency_ms"] for _,event in examples])) if examples else None)


def test_policy(sha):
    if not sha or not re.fullmatch(r"[a-f0-9]{40}",sha):
        raise ValueError("A published real-test policy SHA is required")
    remote=subprocess.check_output(["git","ls-remote","origin","refs/heads/main"],cwd=REPO,text=True).split()[0]
    subprocess.run(["git","merge-base","--is-ancestor",sha,remote],cwd=REPO,check=True)
    path="reports/session12/open_policy.json"
    policy=json.loads(subprocess.check_output(["git","show",f"{sha}:{path}"],cwd=REPO))
    if policy["chosen_on"]!="development" or policy["protocol_sha256"]!=digest(OUT/"PROTOCOL.md"):
        raise ValueError("Real test seal and protocol differ")
    if policy["manual_review"] is not True or policy["threshold"] not in POLICY_GRID:
        raise ValueError("Unexpected review policy")
    required = (
        "operia/invoice_inference.py", "operia/invoice_io.py", "operia/real_evaluation.py", "uv.lock",
        "reports/session06b/models.json", "reports/session06b/training_grid.json",
        "reports/session41/training_grid.json",
        *(f"reports/session11/frozen_models/{name}" for name in (
            "policies.json", "logistic_transform.json", "logistic.joblib",
            "xgboost_transform.json", "xgboost.joblib")),
    )
    for name in required:
        published = subprocess.check_output(["git", "show", f"{sha}:{name}"], cwd=REPO)
        if policy["files"].get(name) != digest(REPO/name) or digest(REPO/name) != hashlib.sha256(published).hexdigest():
            raise ValueError(f"Published freeze differs from local file: {name}")
    return policy["threshold"]


def run(index,root,output,phase,seal=None,paddle=False):
    index,root,output=map(private_path,(index,root,output))
    threshold=test_policy(seal) if phase=="test" else None
    # The index holds group and duplicate metadata. Reference files are read only for the selected split.
    bundle=json.loads(index.read_text())
    if any({"fields", "transcript"} & r.keys() for r in bundle["documents"]):
        raise ValueError("Held references must stay in separate files")
    adju={tuple(sorted((r["a"],r["b"]))) for r in bundle.get("adjudications",[])
          if r["resolution"]=="distinct_documents" and r.get("reviewer")}
    verify_index(bundle["documents"],adju)
    chosen=[r for r in bundle["documents"] if r["split"]==phase]
    if not chosen:
        raise ValueError("No authorized documents for this phase")
    groups=defaultdict(list)
    for index_row in chosen:
        reference=private_path(index.parent/index_row["annotation"])
        record={**index_row,**json.loads(reference.read_text())}
        if any(record[k]!=v for k,v in index_row.items()):
            raise ValueError("Annotation cannot override cohort identity")
        data=verify_document(record,root)
        for model in MODELS_ALLOWED:
            normal=inference(data,model=model,mode="ocr",paddle=paddle and model=="logistic")
            groups[f"{model}/ocr"].append((record,normal))
            automatic=normal
            if normal["document_kind"]=="pdf" and normal["route_reason"] is None:
                native=inference(data,model=model,mode="native")
                groups[f"{model}/pdf_native_paired"].append((record,native))
                groups[f"{model}/pdf_ocr_paired"].append((record,normal))
                automatic=native
            groups[f"{model}/auto"].append((record,automatic))
    results={k:summary(v,threshold if k.startswith("logistic/") else None) for k,v in groups.items()}
    if paddle:
        paired=[(r,event) for r,event in groups["logistic/ocr"]
                if event["shadow"] and event["shadow"]["status"]=="ok"]
        alternative=[]
        for r,event in paired:
            pc=event["shadow"]["candidates"]
            decision=select(pc)
            fields={name:dict(value=decision[name]["value"],evidence_box=decision[name]["box"],confidence=None)
                    if name in decision else dict(value=None,evidence_box=None,confidence=None) for name in FIELDS}
            alternate={**event,"route":"paddle_shadow","fields":fields,
                       "candidates":pc,"ocr_text":"","latency_ms":event["shadow"]["latency_ms"]}
            alternative.append((r,alternate))
        results["logistic/paddle_shadow_union"]=summary(paired,threshold,union=True)
        results["paddle_shadow_only_paired"]=summary(alternative)
        results["logistic/ocr_paddle_paired"]=summary(paired,threshold)
        results["paddle_shadow_available"]=len(paired)
    if phase=="development":
        trials=[summary(groups["logistic/ocr"],cutoff) for cutoff in POLICY_GRID]
        good=[r for r in trials if r["guardrail"]["targets_demonstrated"]]
        results["policy_search"]=dict(trials=trials,proposal=(
            max(good,key=lambda r:r["slices"]["overall"]["coverage"])["head_threshold"] if good else None),
            qualified=bool(good),manual_review=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(phase=phase,manual_review=True,results=results),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("index",type=Path)
    p.add_argument("input_dir",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--phase",choices=("development","test","ood"),required=True)
    p.add_argument("--seal")
    p.add_argument("--paddle",action="store_true")
    a=p.parse_args()
    run(a.index,a.input_dir,a.output,a.phase,a.seal,a.paddle)
