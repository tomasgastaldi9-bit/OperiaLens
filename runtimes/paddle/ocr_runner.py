"""Isolated CPU PaddleOCR worker with explicitly local model assets."""
import argparse
import hashlib
import json
import os
import resource
from pathlib import Path
from time import perf_counter

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import paddle
import paddleocr
from paddleocr import PaddleOCR


def segments(words,boxes):
    texts, coordinates = [], []
    def flush():
        if texts:
            yield "".join(texts), [min(b[0] for b in coordinates),min(b[1] for b in coordinates),
                                   max(b[2] for b in coordinates),max(b[3] for b in coordinates)]
            texts.clear()
            coordinates.clear()
    for text,box in zip(words,boxes,strict=True):
        if not text.strip():
            yield from flush()
        else:
            texts.append(text)
            coordinates.append([int(v) for v in box])
    yield from flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--onednn", action="store_true")
    p.add_argument("--max-det-side", type=int)
    args = p.parse_args()
    start=perf_counter()
    limit = ({"text_det_limit_side_len": args.max_det_side, "text_det_limit_type": "max"}
             if args.max_det_side else {})
    ocr=PaddleOCR(device="cpu",cpu_threads=2,enable_mkldnn=args.onednn,
                  use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False,
                  text_detection_model_name="PP-OCRv5_mobile_det",text_detection_model_dir="data/session10_assets/det",
                  text_recognition_model_name="en_PP-OCRv5_mobile_rec",text_recognition_model_dir="data/session10_assets/rec",
                  return_word_box=True,text_rec_score_thresh=0., **limit)
    load=perf_counter()-start
    rows=[]
    for item in json.loads(args.manifest.read_text()):
        with Path(item["path"]).open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() != item["sha256"]:
                raise ValueError(f'Frozen image changed: {item["path"]}')
        start=perf_counter()
        data=next(iter(ocr.predict(item["path"]))).json["res"]
        tokens=[]
        for line, (words, boxes, confidence) in enumerate(zip(data["text_word"],data["text_word_boxes"],data["rec_scores"],strict=True)):
            for text,box in segments(words,boxes):
                tokens.append(dict(text=text,box=box,confidence=float(confidence)*100,line=line))
        rows.append(dict(id=item["id"],profile=item["profile"],split=item["split"],
                         latency_ms=(perf_counter()-start)*1000,tokens=tokens,text="\n".join(data["rec_texts"]),
                         line_boxes=data["rec_boxes"],line_scores=data["rec_scores"]))
        print(item["id"],len(tokens),round(rows[-1]["latency_ms"]),flush=True)
    args.output.write_text(json.dumps(dict(paddle=paddle.__version__,paddleocr=paddleocr.__version__,threads=2,onednn=args.onednn,
                    load_seconds=load,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,rows=rows))+"\n")


if __name__=="__main__":
    main()
