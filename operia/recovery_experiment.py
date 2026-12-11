"""Paired OCR recovery, explicit provenance and selective fallback evaluation."""
import argparse
import json
import re
from collections import Counter, defaultdict
from statistics import median
from time import perf_counter

import numpy as np

from operia.audit_candidates import candidates
from operia.audit_ocr import aggregate, measure
from operia.dataset import FIELDS, write_json
from operia.extraction import match_label, normalize
from operia.features import load_tables, packed_json
from operia.logistic_metrics import group_candidates, prf, safe
from operia.pilot import overlap
from operia.ranking_experiment import choices, rule_choices
from operia.recovery_audit import OUT, archive, frozen, sheet
from operia.session10_assets import get


def preflight():
    for name in ("det","rec"):
        get(name)


def paddle_candidates(result):
    groups=defaultdict(list)
    for token in result["tokens"]:
        groups[token["line"]].append(dict(token))
    for group in groups.values():
        text=" ".join(token["text"] for token in group)
        if ":" not in text and match_label(text.casefold())[1] == 0:
            group[-1]["text"]+=":"
    proposed=candidates([token for group in groups.values() for token in group])
    return [proposal(c,"paddle") for c in proposed]


def proposal(c, engine):
    return dict(field=c["field"],value=c["value"],box=c["box"],engine=engine,
                rule_rejection=c["rule_rejection"],label_edits=c["features"]["label_edits"],
                confidence=c["features"]["mean_confidence"])


def same_evidence(a,b):
    return (a["field"]==b["field"] and a["value"]==b["value"] and a["box"] is not None
            and b["box"] is not None and overlap(a["box"],b["box"]))


def deduplicate(items):
    distinct=[]
    for item in items:
        existing=next((r for r in distinct if same_evidence(item,r)),None)
        if existing is None:
            distinct.append({**item,"witnesses":[item]})
        else:
            existing["witnesses"].append(item)
    return distinct


def select(items):
    """Within-engine deterministic extraction. Competing values cause abstention."""
    groups=defaultdict(list)
    for r in items:
        if r["rule_rejection"] is None:
            groups[r["field"]].append(r)
    return {f:max(rows,key=lambda r:r["confidence"]) for f,rows in groups.items()
            if len({r["value"] for r in rows})==1}


def union_decision(tess,paddle):
    result={}
    for f in FIELDS:
        a,b=tess.get(f),paddle.get(f)
        if a and b and a["value"]!=b["value"]:
            continue
        if a or b:
            result[f]=a or b
    return result


def baseline(tables):
    train=tables["train"]
    info=archive("session06b/training_grid.json")["hybrid"]
    oof=archive("session06b/oof_scores.json.gz",True)[f'{info["name"]}:{info["c"]}']
    selected={**choices(group_candidates(train["metadata"],oof),info["policy"]),**rule_choices(train)}
    output=defaultdict(dict)
    for (image,field),(_,i,value) in selected.items():
        output[image][field]=dict(value=value,box=train["metadata"][i]["box"],engine="tesseract")
    historical=archive("session08/diagnostic_predictions.json.gz",True)["documents"]["hybrid"]
    for c in historical:
        if c["value"] is not None:
            output[c["image_id"]][c["field"]]=dict(value=c["value"],box=c["box"],engine="tesseract")
    return output


def evidence(candidate,ref,field):
    if not candidate or candidate["box"] is None or candidate["value"]!=ref["values"][field]:
        return False
    return any(e["field"]==field and e["value"]==candidate["value"] and overlap(candidate["box"],e["box"])
               for e in ref["evidence"])


def reachable(items,ref,field):
    return any(evidence(c,ref,field) for item in items if item["field"]==field
               for c in item.get("witnesses",[item]))


def metric_rows(records, outputs, pools=None):
    bins=defaultdict(Counter)
    for r in records:
        values=outputs.get(r["id"],{})
        exact_value=exact_evidence=True
        key=[r["split"],f'{r["split"]}/{r["profile"]}']
        for f,truth in r["values"].items():
            proposal=values.get(f)
            value=proposal["value"] if proposal else None
            correct_value=truth==value
            correct_evidence=evidence(proposal,r,f) or (truth is None and proposal is None)
            exact_value &= correct_value
            exact_evidence &= correct_evidence
            stats=dict(slots=1,expected=truth is not None,answered=proposal is not None,
                       value_correct=correct_value,evidence_correct=correct_evidence,
                       value_tp=correct_value and truth is not None,
                       evidence_tp=correct_evidence and truth is not None,
                       null_predictions=truth is None and proposal is not None)
            if pools is not None:
                stats["reachable"]=reachable(pools.get(r["id"],[]),r,f)
            for group in (*key,f'{r["split"]}/field/{f}'):
                bins[group].update(stats)
        for group in key:
            bins[group].update(pages=1,exact_value=exact_value,exact_evidence=exact_evidence)
    output={}
    for name,c in bins.items():
        output[name]={**c,"value":prf(c["value_tp"],c["answered"],c["expected"]),
                      "evidence":prf(c["evidence_tp"],c["answered"],c["expected"]),
                      "value_accuracy":safe(c["value_correct"],c["slots"]),
                      "evidence_accuracy":safe(c["evidence_correct"],c["slots"]),
                      "coverage":safe(c["answered"],c["slots"]),"abstentions":c["slots"]-c["answered"]}
        if pools is not None:
            output[name]["candidate_recall"]=safe(c["reachable"],c["expected"])
    for split in {r["split"] for r in records}:
        for kind in ("value","evidence"):
            output[split][f"macro_{kind}_f1"]=sum(output[f"{split}/field/{field}"][kind]["f1"] for field in FIELDS)/len(FIELDS)
    return output


def fallback_score(refs, additions):
    counts=Counter()
    for r in refs:
        for field,answer in additions.get(r["id"],{}).items():
            counts["answers"]+=1
            counts["correct"]+=evidence(answer,r,field)
            counts["null"]+=r["values"][field] is None
    return dict(answers=counts["answers"],correct=counts["correct"],errors=counts["answers"]-counts["correct"],
                null_predictions=counts["null"],precision=safe(counts["correct"],counts["answers"]))


def gated(fallback_name,refs,primary,paddle,pool):
    additions=defaultdict(dict)
    for r in refs:
        key=r["id"]
        for f,c in paddle.get(key,{}).items():
            if f in primary.get(key,{}) or fallback_name=="off":
                continue
            if fallback_name in ("exact","agreement") and c["label_edits"]!=0:
                continue
            if fallback_name=="agreement" and not any(same_evidence(c,a) for a in pool[key]):
                continue
            additions[key][f]=c
    return additions


def changes(records, primary, alternatives):
    result=defaultdict(Counter)
    for ref in records:
        first=primary.get(ref["id"],{})
        for method, outputs in alternatives.items():
            second=outputs.get(ref["id"],{})
            for field in FIELDS:
                a,b=first.get(field),second.get(field)
                before,after=evidence(a,ref,field),evidence(b,ref,field)
                result[f'{ref["split"]}/{method}'].update(
                    correct_gained=after and not before,correct_lost=before and not after,
                    newly_incorrect=b is not None and not after and (a is None or before),
                    incorrect_on_previously_abstained=b is not None and not after and a is None)
    return result


def compare_paddle(records,pages,primary,paddle_result):
    pp, ts, unique, union, union_answers = {}, {}, {}, {}, {}
    timings=defaultdict(list)
    ms={}
    for row in paddle_result["rows"]:
        key=row["id"]
        start=perf_counter()
        pp[key]=paddle_candidates(row)
        paddle_ms=row["latency_ms"]+(perf_counter()-start)*1000
        ts[key]=[proposal(c,"tesseract") for c in pages[key]["candidates"]]
        start=perf_counter()
        unique[key]=select(pp[key])
        union[key]=deduplicate([*ts[key],*pp[key]])
        union_answers[key]=union_decision(select(ts[key]),unique[key])
        decision_ms=(perf_counter()-start)*1000
        ms[key]=dict(paddle_ms=paddle_ms,union_additional_ms=decision_ms,
                     tesseract_subprocess_ms=pages[key]["ocr"]["latency_ms"])
        for engine,tokens in (("tesseract",pages[key]["ocr"]),("paddle",row)):
            for order,raw in measure(records[key],tokens).items():
                for group in (row["split"],f'{row["split"]}/{row["profile"]}'):
                    timings[engine,order,group].append(raw)
    sample=[records[key] for key in pp]
    train=[r for r in sample if r["split"]=="train"]
    val=[r for r in sample if r["split"]=="validation"]
    baseline_group=metric_rows(sample,primary,ts)
    floor=baseline_group["train"]["evidence"]["precision"]
    tuning={}
    for mode in ("agreement","exact","deterministic","off"):
        tuning[mode]=fallback_score(train,gated(mode,train,primary,unique,ts))
    eligible=[mode for mode,r in tuning.items() if r["answers"]>=5 and r["precision"]>=floor]
    chosen=max(eligible,key=lambda mode:(tuning[mode]["correct"],tuning[mode]["precision"])) if eligible else "off"
    additions=gated(chosen,sample,primary,unique,ts)
    combined={r["id"]:{**primary.get(r["id"],{}),**additions.get(r["id"],{})} for r in sample}
    recovered=[]
    for r in sample:
        for f in FIELDS:
            old=reachable(ts[r["id"]],r,f)
            new=reachable(union[r["id"]],r,f)
            if new and not old:
                recovered.append(dict(id=r["id"],split=r["split"],profile=r["profile"],field=f,
                       expected=r["values"][f],
                       boxes=[c["box"] for c in pp[r["id"]] if c["field"]==f and evidence(c,r,f)]))
    selected=[]
    seen=set()
    for row in sorted(recovered,key=lambda r:(r["profile"]!="jpeg_low_resolution",r["id"])):
        if row["id"] not in seen:
            selected.append((row,records[row["id"]]))
            seen.add(row["id"])
        if len(selected)==12:
            break
    if selected:
        sheet(selected,OUT/"recovered_visual_audit.png")
    assessment=dict(tesseract_hybrid=baseline_group,paddle=metric_rows(sample,unique,pp),
                    union=metric_rows(sample,union_answers,union),fallback=metric_rows(sample,combined,union))
    distribution=defaultdict(Counter)
    for ref in sample:
        key=ref["id"]
        for engine,pool in (("tesseract",ts[key]),("paddle",pp[key])):
            for item in pool:
                bucket=distribution[f'{ref["split"]}/{engine}/{item["field"]}']
                bucket.update(candidates=1,positives=evidence(item,ref,item["field"]),
                              accepted_by_geometry=item["rule_rejection"] is None,
                              exact_label=item["label_edits"]==0,
                              no_label=item["label_edits"] is None)
    union_count={key:len(rows) for key,rows in union.items()}
    return dict(methods=assessment,changes=changes(sample,primary,dict(paddle=unique,union=union_answers,fallback=combined)),ocr={"/".join(k):aggregate(v) for k,v in timings.items()},
                fallback=dict(selected=chosen,training_precision_floor=floor,min_training_additions=5,
                              training_trials=tuning,diagnostic_additions=fallback_score(val,additions)),
                recovered=recovered,distribution=distribution,union_candidates_by_page=union_count,page_latency=ms),dict(tesseract=ts,paddle=pp,union=union,
                                                          union_selections=union_answers,fallback_selections=combined,
                                                          paddle_selections=unique)


def vlm_metrics(records,primary,paddle_routes=None):
    result=json.loads((OUT/"vlm_predictions.json").read_text())
    output={}
    sample=[]
    counts=defaultdict(Counter)
    raw_audit=[]
    for row in result["rows"]:
        r=records[row["id"]]
        sample.append(r)
        output[r["id"]]={f:dict(value=v,box=None,engine="smolvlm") for f,v in row["values"].items() if v is not None}
        observed={e["value"] for e in r["evidence"]}
        mentions=[]
        for key, text in re.findall(r'"([a-z_]+)"\s*:\s*("(?:(?:\\.)|[^"\\])*")',row["raw"]):
            if key not in FIELDS:
                continue
            value=normalize(key,json.loads(text))
            if value is not None:
                classification=("correct_field" if value==r["values"][key] else
                                "other_reference_value" if value in observed else "unsupported")
                mentions.append(dict(field=key,value=value,classification=classification))
        raw_audit.append(dict(id=r["id"],split=r["split"],mentions=mentions))
        counts[r["split"]].update(pages=1,json_valid=row["json_valid"],schema_valid=row["schema_valid"],
                 raw_normalizable_mentions=len(mentions),
                 raw_unsupported_mentions=sum(m["classification"]=="unsupported" for m in mentions),
                 unsupported=len(row["unsupported_fields"]),arithmetic_committed=row["arithmetic_consistent"] is not None,
                 arithmetic_consistent=row["arithmetic_consistent"] is True,
                 completed_under_limit=row["generated_tokens"]<112)
    comparison=dict(direct=metric_rows(sample,output),primary=metric_rows(sample,primary))
    if paddle_routes:
        for name in ("paddle_selections","union_selections","fallback_selections"):
            if all(r["id"] in paddle_routes[name] for r in sample) or name!="fallback_selections":
                comparison[name]=metric_rows(sample,paddle_routes[name])
    return dict(methods=comparison,format_counts=counts,latency_median_ms=median(r["latency_ms"] for r in result["rows"]),
                peak_rss_mib=result["peak_rss_mib"],grounded_outputs=0,raw_mentions_audit=raw_audit)


def run():
    pages,records=frozen()
    pages={p["id"]:p for p in pages}
    primary=baseline(load_tables())
    r=json.loads((OUT/"paddle_predictions.json").read_text())
    paddle,routes=compare_paddle(records,pages,primary,r)
    paddle["peak_rss_mib"]=r["peak_rss_mib"]
    paddle["paddle_median_full_ms"]=median(p["paddle_ms"] for p in paddle["page_latency"].values())
    write_json(OUT/"comparison.json",dict(full_historical_candidate_ceiling=[497,685],
             paddle=paddle,vlm=vlm_metrics(records,primary,routes),validation="reused diagnostic; no test families"))
    packed_json(OUT/"candidate_provenance.json.gz",routes)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--preflight",action="store_true")
    (preflight if parser.parse_args().preflight else run)()
