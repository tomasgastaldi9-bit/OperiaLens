"""Diagnose frozen candidate misses with renderer evidence, offline only."""
import gzip
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from operia.dataset import FIELDS, digest, write_json
from operia.extraction import normalize
from operia.features import packed_json
from operia.pilot import overlap

BASE = "4e20dbb01440376f3338b9c499c47ce6578c6d49"
OUT = Path("reports/session10")
IMAGES = Path("data/pilot_v2")


def archive(path, compressed=False):
    value = subprocess.check_output(["git", "show", f"{BASE}:reports/{path}"])
    return json.loads(gzip.decompress(value) if compressed else value)


def frozen():
    pages = archive("session41/pilot_v2_pages.json.gz",True)
    manifest = archive("session41/v2_manifest.json.gz",True)
    assert len(pages) == len(manifest) == 500
    assert all(r["split"] in ("train","validation") for r in manifest)
    records = {r["id"]:r for r in manifest}
    assert set(records) == {r["id"] for r in pages}
    return pages,records


def source_image(record):
    path = IMAGES/record["file"]
    if digest(path) != record["sha256"]:
        raise ValueError(f"Frozen image changed: {path}")
    return path


def region_text(tokens, box):
    x0,y0,x1,y1 = box
    selected = []
    for t in tokens:
        x,y,r,b = t.get("image_box",t["box"])
        intersection = max(0,min(r,x1)-max(x,x0))*max(0,min(b,y1)-max(y,y0))
        if intersection/max(1,(r-x)*(b-y)) >= .45:
            selected.append((x,t["text"]))
    return " ".join(word for _,word in sorted(selected))


def diagnose(page,ref,field,expected):
    refs = [r for r in ref["evidence"] if r["field"] == field]
    tokens = page["ocr"]["tokens"]
    candidates = [c for c in page["candidates"] if c["field"] == field]
    if any(c["positive"] for c in candidates):
        return "reachable",[],refs
    texts = [region_text(tokens,e["box"]) for e in refs]
    aligned = [text for text in texts if text]
    if not refs:
        cause = "missing_reference_geometry"
    elif any(normalize(field,t) == expected for t in aligned):
        cause = "association_witness" if any(c["value"] == expected for c in candidates) else "candidate_generation_witness"
    elif any(" " in t and normalize(field,t.replace(" ","")) == expected for t in aligned):
        cause = "segmentation_witness"
    elif any(t.casefold() == expected.casefold() for t in aligned):
        cause = "normalization_witness"
    elif not aligned:
        cause = "no_aligned_ocr_token"
    else:
        cause = "recognition_or_region_mismatch"
    return cause,texts,refs


def sheet(selected,path):
    canvas = Image.new("RGB",(1050,250*((len(selected)+2)//3)),"white")
    d=ImageDraw.Draw(canvas)
    for i,(row,record) in enumerate(selected):
        x,y = i%3*350,i//3*250
        with Image.open(source_image(record)) as im:
            thumbnail=im.convert("RGB")
            thumbnail.thumbnail((345,175))
            canvas.paste(thumbnail,(x,y+25))
            if row["boxes"]:
                a,b,c,e=row["boxes"][0]
                crop=im.crop((max(0,a-4),max(0,b-4),min(im.width,c+4),min(im.height,e+4))).convert("RGB")
                crop=crop.resize((crop.width*2,crop.height*2))
                crop.thumbnail((330,42))
                canvas.paste(crop,(x,y+203))
        d.text((x+2,y+2),f'{i+1:02d} {row["id"]} {row["field"]}',fill="black")
    canvas.save(path)


def run():
    pages,manifest=frozen()
    groups=defaultdict(Counter)
    misses=[]
    for page in pages:
        record=manifest[page["id"]]
        for field,expected in record["values"].items():
            if expected is None:
                continue
            cause,texts,refs=diagnose(page,record,field,expected)
            for key in (record["split"],f'{record["split"]}/{record["profile"]}',f'{record["split"]}/field/{field}'):
                groups[key][cause]+=1
            if cause!="reachable":
                misses.append(dict(id=record["id"],split=record["split"],profile=record["profile"],
                    field=field,expected=expected,cause=cause,ocr_region=texts,boxes=[r["box"] for r in refs]))
    selected=[]
    seen=set()
    for row in misses:
        if row["split"]=="train" and row["profile"]=="jpeg_low_resolution" and row["boxes"] and row["id"] not in seen:
            selected.append((row,manifest[row["id"]]))
            seen.add(row["id"])
            if len(selected)==12:
                break
    write_json(OUT/"baseline_misses.json",dict(source=BASE,counts=groups,visual_sample=[r for r,_ in selected]))
    packed_json(OUT/"baseline_miss_rows.json.gz",misses)
    sheet(selected,OUT/"baseline_visual_audit.png")


if __name__=="__main__":
    run()
