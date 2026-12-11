"""Local zero-shot image-to-JSON extraction with evidence left unlocalized."""
import argparse
import json
import resource
from decimal import Decimal
from time import perf_counter

from PIL import Image

from operia.dataset import FIELDS, write_json
from operia.extraction import normalize
from operia.recovery_audit import OUT, frozen, source_image
from operia.session10_assets import get

PROMPT = (
    'Read this invoice image. Return one JSON object only with exactly these keys: '
    'supplier, invoice_number, date, currency, subtotal, tax, total. '
    'Use strings for visible values, ISO YYYY-MM-DD for dates, USD or EUR for currency, '
    'and amounts with two decimals. Use null if a value is missing, ambiguous or illegible. '
    'Copy what is shown. Do not calculate or guess any missing values.'
)
COMPACT_PROMPT = (
    'Extract the printed invoice values. Reply with exactly this JSON structure, replacing each null only if '
    'the value is unambiguous and readable. Date format YYYY-MM-DD, currency USD or EUR, amounts as strings with two decimals. '
    'Never calculate missing values. '
    '{"supplier":null,"invoice_number":null,"date":null,"currency":null,"subtotal":null,"tax":null,"total":null}'
)
DIAGNOSTIC = {"080_clean", "084_jpeg_low_resolution"}
SMOKE = {"000_clean", "004_jpeg_low_resolution"}


def no_duplicate_keys(pairs):
    d={}
    for key,value in pairs:
        if key in d:
            raise ValueError("duplicate key")
        d[key]=value
    return d


def parse(text):
    result=dict.fromkeys(FIELDS)
    try:
        record=json.loads(text,object_pairs_hook=no_duplicate_keys)
    except (ValueError,TypeError):
        return result,False,False,[]
    if not isinstance(record,dict) or set(record)!=set(FIELDS):
        return result,True,False,[]
    invalid=[]
    for field,value in record.items():
        if value is None:
            continue
        if not isinstance(value,str) or (clean:=normalize(field,value)) is None:
            invalid.append(field)
        else:
            result[field]=clean
    return result,True,not invalid,invalid


def run(smoke):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(2)
    root=get("vlm")
    start=perf_counter()
    processor=AutoProcessor.from_pretrained(root,local_files_only=True,use_fast=False)
    model=AutoModelForImageTextToText.from_pretrained(root,local_files_only=True,
                      use_safetensors=True,dtype=torch.float32).cpu().eval()
    load_seconds=perf_counter()-start
    _,manifest=frozen()
    if smoke:
        docs=[r for r in manifest.values() if r["split"]=="train" and r["id"] in SMOKE]
        assert len(docs)==2
    else:
        if not (OUT/"vlm_smoke.json").is_file():
            raise ValueError("Run the training-only smoke test before expanding")
        docs=[r for r in manifest.values() if (r["split"]=="train" and r["id"] in SMOKE)
                                     or (r["split"]=="validation" and r["id"] in DIAGNOSTIC)]
        docs.sort(key=lambda r:(r["split"]!="train",r["id"]))
        assert len(docs)==4
    instruction=PROMPT if smoke else COMPACT_PROMPT
    prompt=processor.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"text","text":instruction}]}],
                                         add_generation_prompt=True)
    rows=[]
    for r in docs:
        start=perf_counter()
        path=source_image(r)
        with Image.open(path) as image:
            inputs=processor(text=prompt,images=[image.convert("RGB")],return_tensors="pt")
        with torch.inference_mode():
            generated=model.generate(**inputs,do_sample=False,max_new_tokens=160 if smoke else 112)
        new=generated[:,inputs["input_ids"].shape[1]:]
        text=processor.batch_decode(new,skip_special_tokens=True)[0].strip()
        latency=(perf_counter()-start)*1000
        values,valid,schema,invalid=parse(text)
        observed={e["value"] for e in r["evidence"]}
        amounts=[values[f] for f in ("subtotal","tax","total")]
        consistency=None if not all(v is not None for v in amounts) else Decimal(amounts[0])+Decimal(amounts[1])==Decimal(amounts[2])
        rows.append(dict(id=r["id"],split=r["split"],profile=r["profile"],latency_ms=latency,
                         generated_tokens=new.shape[1],raw=text,values=values,json_valid=valid,schema_valid=schema,
                         invalid_fields=invalid,arithmetic_consistent=consistency,
                         unsupported_fields=[f for f,v in values.items() if v is not None and v not in observed]))
        print(r["id"],round(latency),valid,schema,flush=True)
    write_json(OUT/("vlm_smoke.json" if smoke else "vlm_predictions.json"),dict(
        model="HuggingFaceTB/SmolVLM-256M-Instruct",torch=str(torch.__version__),
        transformers=transformers.__version__,cpu_threads=2,load_seconds=load_seconds,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,prompt=instruction,rows=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    run(parser.parse_args().smoke)
