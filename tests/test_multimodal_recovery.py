import json

from operia.multimodal_vlm import parse
from operia.recovery_audit import FIELDS, OUT
from operia.recovery_experiment import deduplicate, evidence, gated, reachable, select, union_decision


def rec(**values):
    return {**dict.fromkeys(FIELDS), **values}


def candidate(value,engine,box,confidence):
    return dict(field="total",value=value,box=box,engine=engine,confidence=confidence,rule_rejection=None,
                label_edits=0)


def test_union_retains_engine_provenance_and_never_compares_confidence_between_engines():
    t=candidate("10.00","tesseract",[10,10,30,30],25)
    p=candidate("10.00","paddle",[10,10,30,30],99)
    merged=deduplicate([t,p])
    assert len(merged)==1 and {c["engine"] for c in merged[0]["witnesses"]}=={"tesseract","paddle"}
    assert union_decision(select([t]),select([p]))["total"]==t
    p["value"]="11.00"
    assert union_decision(select([t]),select([p]))=={}
    same_value_far=candidate("10.00","paddle",[100,100,120,120],99)
    assert len(deduplicate([t,same_value_far]))==2


def test_json_rejects_duplicate_and_unlocalized_correct_value_stays_ungrounded():
    values,valid,shape,invalid=parse(json.dumps(rec(total="10,00",tax=5)))
    assert valid and not shape and invalid==["tax"] and values["total"]=="10.00"
    assert not parse('{"total":"10.00","total":"11.00"}')[1]
    r=dict(id="demo",values=rec(total="10.00"),evidence=[dict(field="total",value="10.00",box=[10,10,30,30])])
    assert not evidence(dict(value="10.00",box=None),r,"total")
    t=candidate("10.00","tesseract",[10,10,30,30],10)
    p=candidate("10.00","paddle",[100,100,120,120],99)
    assert reachable(deduplicate([p,t]),r,"total")
    assert gated("deterministic",[r],{"demo":{"total":t}},{"demo":{"total":p}},{"demo":[t]})=={}


def test_diagnostic_preserves_same_ocr_cohort_and_archived_ceiling():
    d=json.loads((OUT/"comparison.json").read_text())
    assert d["full_historical_candidate_ceiling"]==[497,685]
    for split in ("train","validation"):
        rows=[m[split] for m in d["paddle"]["methods"].values()]
        assert {r["pages"] for r in rows}=={24}
        assert len({r["expected"] for r in rows})==1
        assert d["paddle"]["methods"]["union"][split]["reachable"] >= rows[0]["reachable"]
    assert d["vlm"]["grounded_outputs"]==0
