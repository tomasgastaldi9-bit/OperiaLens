"""Render representative degradation and nearest-template overlays."""
import argparse
from collections import defaultdict

from PIL import Image,ImageDraw

from operia.dataset import digest,write_json
from operia.pilot import PROFILES
from operia.scale_dataset import OUT,ROOT,manifest


def open_image(r):
    path=ROOT/r["split"]/r["file"]
    if digest(path)!=r["sha256"]:
        raise ValueError(path)
    with Image.open(path) as im:
        return im.convert("RGB")


def montage(groups,path):
    cols=max(len(row) for row in groups)
    canvas=Image.new("RGB",(cols*235,len(groups)*181),"white")
    draw=ImageDraw.Draw(canvas)
    for i,row in enumerate(groups):
        for j,r in enumerate(row):
            tile=open_image(r)
            pen=ImageDraw.Draw(tile)
            for e in r["evidence"]:
                pen.rectangle(e["box"],outline="#b91c1c",width=2)
            tile.thumbnail((230,156))
            x,y=j*235,i*181
            canvas.paste(tile,(x,y+20))
            draw.text((x+2,y+1),f'F{r["family"]} {r["original"]} {r["profile"]}',fill="black")
    canvas.save(path)


def run(include_test=False):
    development=("train","validation")
    splits=(*development,"test") if include_test else development
    rows={s:manifest(s) for s in splits}
    groups=[]
    for s in splits:
        by=defaultdict(list)
        for r in rows[s]:
            if r["slot"]==0:
                by[r["family"]].append(r)
        for f in sorted(by)[:6]:
            pages={r["profile"]:r for r in by[f]}
            groups.append([pages[k] for k in PROFILES])
    montage(groups,OUT/("all_visual.png" if include_test else "development_visual.png"))
    train=[r for r in rows["train"] if r["profile"]=="clean"]
    matches=[]
    for s in splits[1:]:
        other=[r for r in rows[s] if r["profile"]=="clean"]
        candidates=sorted(((int(a["dhash"],16)^int(b["dhash"],16)).bit_count(),a["id"],b["id"],a,b)
                          for a in train for b in other)
        for distance,_,_,a,b in candidates[:4]:
            matches.append(dict(split=s,distance=distance,train=a["id"],other=b["id"],
                                matching_fields=[k for k,v in a["values"].items() if v==b["values"][k]]))
    write_json(OUT/("near_pairs_all.json" if include_test else "near_pairs_dev.json"),matches)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--include-test",action="store_true")
    run(p.parse_args().include_test)
