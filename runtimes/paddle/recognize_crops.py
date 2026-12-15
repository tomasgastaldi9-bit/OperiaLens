"""Read prelocalized single-line crops with pinned PP-OCRv5 English weights."""
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import paddle
import paddleocr
from paddleocr import TextRecognition


def main(manifest, output):
    start = perf_counter()
    recognizer = TextRecognition(
        model_name="en_PP-OCRv5_mobile_rec", model_dir="data/session10_assets/rec",
        device="cpu", cpu_threads=1, enable_mkldnn=False,
    )
    load_ms = (perf_counter() - start) * 1000
    rows = []
    for crop in json.loads(Path(manifest).read_text()):
        path = Path(crop["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != crop["sha256"]:
            raise ValueError("Frozen crop changed")
        start = perf_counter()
        item = next(iter(recognizer.predict(str(path), batch_size=1))).json["res"]
        rows.append(dict(id=crop["id"], text=item["rec_text"], confidence=item["rec_score"],
                         latency_ms=(perf_counter() - start) * 1000))
    Path(output).write_text(json.dumps(dict(
        paddle=paddle.__version__, paddleocr=paddleocr.__version__, load_ms=load_ms, rows=rows
    )) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
