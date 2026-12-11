"""Resumable, hash-checked V3 OCR batches on preregistered page cohorts."""
import argparse
import gzip
import json
import resource
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2

from operia.audit_candidates import candidates
from operia.audit_ocr import Configuration,measure,read
from operia.dataset import digest,write_json
from operia.features import packed_json
from operia.recovery_audit import archive
from operia.recovery_experiment import paddle_candidates,proposal
from operia.scale_dataset import OUT,ROOT,manifest,seal_check
from operia.session10_assets import get

CACHE=OUT/"ocr"
LIMITS={"train":4,"validation":3,"test":4}
PADDLE_SLOTS={"train":1,"validation":1,"test":2}


def cohort(rows,engine,split):
    if engine=="tesseract":
        return [r for r in rows if r["slot"]<LIMITS[split]]
    profiles={"jpeg_low_resolution"} if split=="train" else {"clean","jpeg_low_resolution"}
    return [r for r in rows if r["slot"]<PADDLE_SLOTS[split] and r["profile"] in profiles]


def shard(engine,split,n):
    return CACHE/f"{engine}_{split}_{n:03}.json.gz"


def batches(selected,engine):
    size=30 if engine=="tesseract" else 6
    return [selected[i:i+size] for i in range(0,len(selected),size)]


def verify(path,record):
    if digest(path)!=record["sha256"]:
        raise ValueError(f"Image quality or content changed: {path}")


def write_atomic(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".pending")
    packed_json(temp,payload)
    temp.replace(path)


def observed(engine,split,records):
    selected=cohort(records,engine,split)
    result=[]
    for n,part in enumerate(batches(selected,engine)):
        path=shard(engine,split,n)
        payload=json.loads(gzip.decompress(path.read_bytes()))
        rows=payload["rows"]
        assert [(r["id"],r["sha256"]) for r in rows]==[(r["id"],r["sha256"]) for r in part]
        result.extend(rows)
    return result


def run(engine,split,seal=None,only=None):
    if split=="test":
        seal_check(seal)
    cv2.setNumThreads(1)
    records=manifest(split)
    plan=batches(cohort(records,engine,split),engine)
    if engine=="paddle":
        get("det")
        get("rec")
    config=Configuration(**archive("session41/training_grid.json")["winner"])
    for n,part in enumerate(plan):
        if only is not None and n!=only:
            continue
        target=shard(engine,split,n)
        if target.exists():
            rows=json.loads(gzip.decompress(target.read_bytes()))["rows"]
            assert [(r["id"],r["sha256"]) for r in rows]==[(r["id"],r["sha256"]) for r in part]
            continue
        if engine=="tesseract":
            def process(r):
                path=ROOT/split/r["file"]
                verify(path,r)
                start=perf_counter()
                ocr=read(path,config)
                proposals=candidates(ocr["tokens"])
                elapsed=(perf_counter()-start)*1000
                return dict(id=r["id"],sha256=r["sha256"],ocr=ocr,candidates=proposals,
                            ocr_scores=measure(r,ocr),full_ms=elapsed)
            with ThreadPoolExecutor(2) as pool:
                rows=list(pool.map(process,part))
            resources=dict(parent_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                           subprocess_peak_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                request=Path(tmp)/"request.json"
                output=Path(tmp)/"ocr.json"
                write_json(request,[{**{k:r[k] for k in ("id","profile","split","sha256")},
                                     "path":str(ROOT/split/r["file"])} for r in part])
                subprocess.run(["runtimes/paddle/.venv/bin/python","runtimes/paddle/ocr_runner.py",str(request),str(output)],check=True)
                payload=json.loads(output.read_text())
            resources={k:payload[k] for k in ("peak_rss_mib","load_seconds")}
            rows=[]
            for r,ocr in zip(part,payload["rows"],strict=True):
                assert r["id"]==ocr["id"]
                start=perf_counter()
                proposals=paddle_candidates(ocr)
                elapsed=(perf_counter()-start)*1000
                rows.append(dict(id=r["id"],sha256=r["sha256"],ocr=ocr,candidates=proposals,
                                 ocr_scores=measure(r,ocr),full_ms=ocr["latency_ms"]+elapsed))
        write_atomic(target,dict(engine=engine,split=split,resources=resources,rows=rows))
        print(target,len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("engine",choices=("tesseract","paddle"))
    p.add_argument("split",choices=("train","validation","test"))
    p.add_argument("--seal")
    p.add_argument("--batch",type=int)
    a=p.parse_args()
    run(a.engine,a.split,a.seal,a.batch)
