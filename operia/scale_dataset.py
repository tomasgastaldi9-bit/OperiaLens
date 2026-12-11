"""Generate and audit the version-three corpus in remotely gated phases."""
import argparse
import gzip
import itertools
import json
import random
import subprocess
from collections import Counter
from datetime import date,timedelta
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from operia.audit_dataset import STYLES, degrade_v2
from operia.dataset import ALTERNATIVE,FIELDS,FONT_DIR,LABELS,SIZE,digest,transform,write_json
from operia.features import packed_json
from operia.pilot import PROFILES,SPLITS

ROOT=Path("data/pilot_v3")
OUT=Path("reports/session11")
SPLIT_COUNTS={"train":600,"validation":200,"test":200}
PREFIX={"train":10_000,"validation":20_000,"test":30_000}
FIRST=("Alder","Aspen","Bay","Beech","Cobalt","Copper","Cypress","Dune","Elm","Fern","Granite","Harbor",
       "Hazel","Holly","Indigo","Juniper","Laurel","Linden","Marble","Meadow","Oak","Onyx","Opal","Pine",
       "Quartz","Reed","Ridge","Rowan","Sage","Spruce","Stone","Willow")
SECOND=("Industrial Supply","Office Works","Paper Trading","Field Services","Logistics","Parts Depot")
AMOUNTS=("subtotal","tax","total")


def specs(split):
    families=SPLITS[split]
    count=SPLIT_COUNTS[split]
    for i in range(count):
        yield PREFIX[split]+i,families[i%len(families)],i//len(families)


def layout(family,slot,label,font):
    style,variant=family%6,family//6
    width=font.getlength(label)
    offset=variant*3
    if style in (0,2,4):
        col,row=(slot%2,slot//2) if variant%2 else (slot//4,slot%4)
        x,y=38+col*348+offset,72+row*(88 if style!=2 else 75)
        vx=x if style!=2 else max(x+137,x+int(width)+7)
        return x,y,vx,y+(27 if style!=2 else 0)
    x,y=43+offset,70+slot*(40+variant)
    if style==3 and slot>=4:
        x+=146
        y+=44
    vx=385+variant*9 if style==1 else x+(209+variant*6)
    return x,y,vx,y


def render(index,family,split):
    rng=random.Random(11_000_000+index*31+family)
    split_index=("train","validation","test").index(split)
    supply=rng.randrange(48)
    money=Decimal(rng.randrange(290,1_500_000))/100
    rate=Decimal(rng.choice(("0.00","0.05","0.08","0.13","0.21")))
    tax=(rate*money).quantize(Decimal(".01"))
    raw_date=date(2021,1,1)+timedelta(days=rng.randrange(2190))
    values=dict(zip(FIELDS,(
        FIRST[supply%16]+" "+SECOND[supply//16+split_index] + " " + ("North","Central","South")[split_index],
        f"{rng.choice(('INV','BILL','TX'))}-{index}",raw_date.isoformat(),rng.choice(("USD","EUR")),
        f"{money:.2f}",f"{tax:.2f}",f"{money+tax:.2f}")))
    style,variant=family%6,family//6
    choices=LABELS if variant%2 else ALTERNATIVE
    ordered=list(FIELDS)
    random.Random(1100+family).shuffle(ordered)
    image=Image.new("L",SIZE,255)
    draw=ImageDraw.Draw(image)
    face=("DejaVuSans.ttf","DejaVuSerif.ttf","DejaVuSansMono.ttf")[family%3]
    font=ImageFont.truetype(str(FONT_DIR/face),15 if style==2 else 16+family%3)
    tokens,evidence,lines=[],[],[]
    flags=[]
    def put(text,x,y,row):
        box=draw.textbbox((x,y),text,font=font)
        if not (0<=box[0]<box[2]<=SIZE[0] and 0<=box[1]<box[3]<=SIZE[1]):
            raise ValueError((index,text,box))
        draw.text((x,y),text,font=font,fill=22)
        start=0
        for word in text.split():
            at=text.index(word,start)
            left=x+font.getlength(text[:at])
            tokens.append(dict(text=word,box=[round(left),box[1],round(left+font.getlength(word)),box[3]],confidence=100,line=row))
            start=at+len(word)
        lines.append((y,x,text))
        return list(box)
    put("INVOICE",42+variant*11,21,0)
    for slot,field in enumerate(ordered+["payment"]):
        key="total" if field=="payment" else field
        if field=="payment" and (index%5 or values["total"] is None):
            continue
        if field=="tax" and index%11==0:
            values[field]=None
            flags.append("tax_absent")
            continue
        label=("Payment Copy" if field=="payment" else choices[field])+(":" if index%13 else ";")
        x,y,vx,vy=layout(family,slot,label,font)
        if style==4:
            draw.rectangle((x-8,y-6,x+304,y+56),outline=190,width=1)
        elif style==5:
            draw.line((x,y+25,722,y+25),fill=180,width=1)
        value=values[key]
        shown=value
        if key in AMOUNTS and index%4==0:
            shown=format(Decimal(value),",.2f")
            if values["currency"]=="EUR":
                shown=shown.translate(str.maketrans({".":",",",":"."}))
        elif key in AMOUNTS and index%4==1:
            shown=value.replace(".",",")
        elif key=="date" and index%7==0:
            shown=raw_date.strftime("%d %b %Y")
        right=min(728,x+335) if style in (0,2,4) else 728
        if vx+font.getlength(shown)>right:
            vx=max(x, right-int(font.getlength(shown))-2)
            vy=y+25 if vy==y else vy
        put(label,x,y,2*slot+1)
        b=put(shown,vx,vy,2*slot+1+(vy!=y))
        if field=="total" and index%13==0:
            rhs=f"{money+tax+Decimal('1.23'):.2f}"
            if b[2]+font.getlength(rhs)+14<=right:
                put(rhs,b[2]+14,vy,2*slot+1+(vy!=y))
            else:
                put(rhs,vx,vy+24,2*slot+2)
            values["total"]=None
            flags.append("total_ambiguous")
        else:
            evidence.append(dict(field=key,value=value,box=b))
    if any(e["field"]=="total" for e in evidence) and sum(e["field"]=="total" for e in evidence)>1:
        flags.append("total_repeated")
    return np.asarray(image),values,tokens,evidence,"\n".join(text for _,_,text in sorted(lines)),flags


def seal_check(sha):
    if not sha or subprocess.check_output(["git","rev-parse",sha],text=True).strip()!=sha:
        raise ValueError("An exact committed seal SHA is required")
    remote=subprocess.check_output(["git","ls-remote","origin","refs/heads/main"],text=True).split()[0]
    subprocess.run(["git","merge-base","--is-ancestor",sha,remote],check=True)
    seal=json.loads(subprocess.check_output(["git","show",f"{sha}:{OUT}/seal.json"]))
    if not seal["files"]:
        raise ValueError("Empty seal")
    for path,expected in seal["files"].items():
        if digest(Path(path))!=expected:
            raise ValueError(f"Sealed file changed: {path}")


def manifest(split):
    return json.loads(gzip.decompress((OUT/f"manifest_{split}.json.gz").read_bytes()))


def validate_boxes(rows):
    for row in rows:
        for x,y,r,b in [q["box"] for q in row["evidence"]+row["tokens"]]:
            if not (0<=x<r<=SIZE[0] and 0<=y<b<=SIZE[1]):
                raise ValueError((row["id"],x,y,r,b))
        assert all(row["values"][e["field"]]==e["value"] for e in row["evidence"])


def generate(split,sha=None):
    if split=="test":
        seal_check(sha)
    cv2.setNumThreads(1)
    root=ROOT/split
    root.mkdir(parents=True,exist_ok=True)
    result=[]
    for index,family,slot in specs(split):
        image,values,tokens,evidence,reference,flags=render(index,family,split)
        for profile in PROFILES:
            pixels,matrix=degrade_v2(image,profile,index)
            ident=f"v3_{index}_{profile}"
            path=root/f"{ident}.png"
            if not cv2.imwrite(str(path),pixels):
                raise OSError(path)
            fingerprint=cv2.resize(pixels,(17,16),interpolation=cv2.INTER_AREA)
            near=np.packbits(fingerprint[:,1:]>fingerprint[:,:-1]).tobytes().hex()
            result.append(dict(id=ident,original=index,slot=slot,split=split,family=family,profile=profile,
                file=path.name,sha256=digest(path),dhash=near,transform=matrix.tolist(),values=values,
                evidence=transform(evidence,matrix),tokens=transform(tokens,matrix),reference=reference,
                flags=flags,laplacian=float(cv2.Laplacian(pixels,cv2.CV_64F).var()),contrast=int(np.ptp(pixels))))
    validate_boxes(result)
    packed_json(OUT/f"manifest_{split}.json.gz",result)


def audit():
    data={s:manifest(s) for s in SPLIT_COUNTS if (OUT/f"manifest_{s}.json.gz").exists()}
    report={}
    for split,rows in data.items():
        clean=[r for r in rows if r["profile"]=="clean"]
        report[split]=dict(images=len(rows),originals=len(clean),families=sorted({r["family"] for r in rows}),
            suppliers=len({r["values"]["supplier"] for r in clean}),dates=len({r["values"]["date"] for r in clean}),
            amounts={f:len({r["values"][f] for r in clean}) for f in AMOUNTS},
            flags=Counter(f for r in clean for f in r["flags"]),
            profile_quality={profile:dict(median_laplacian=float(np.median([r["laplacian"] for r in rows if r["profile"]==profile])))
                              for profile in PROFILES},
            structural_signatures={str(f):dict(style=STYLES[f%6],variant=f//6,
                slots=[layout(f,s,"Invoice Number:",ImageFont.truetype(str(FONT_DIR/"DejaVuSans.ttf"),16)) for s in range(8)])
                for f in sorted({r["family"] for r in clean})})
    comparisons={}
    for (a,x),(b,y) in itertools.combinations(data.items(),2):
        for key in ("family","original","sha256"):
            assert not {r[key] for r in x}&{r[key] for r in y}
        assert not {r["values"]["supplier"] for r in x}&{r["values"]["supplier"] for r in y}
        ax=[int(r["dhash"],16) for r in x if r["profile"]=="clean"]
        by=[int(r["dhash"],16) for r in y if r["profile"]=="clean"]
        near=sum((i^j).bit_count()<=12 for i in ax for j in by)
        comparisons[f"{a}/{b}"]=dict(shared_family=0,shared_original=0,shared_hash=0,shared_supplier=0,
            clean_near_pairs_hamming_le_12=near,checks=len(ax)*len(by))
    write_json(OUT/"dataset_audit.json",dict(version="V3",splits=report,comparisons=comparisons))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=(*SPLIT_COUNTS,"audit"))
    p.add_argument("--seal")
    args=p.parse_args()
    if args.split=="audit":
        audit()
    else:
        generate(args.split,args.seal)


if __name__=="__main__":
    main()
