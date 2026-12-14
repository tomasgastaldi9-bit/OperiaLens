"""Compare the OCR candidate ceiling on a fixed FATURA2 test subset."""
import argparse
import gzip
import hashlib
import json
import subprocess
from collections import Counter
from io import BytesIO
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from PIL import Image

from operia.external_header_benchmark import TEMPLATE, inside_region
from operia.header_policy_experiment import supplemental_headers
from operia.invoice_io import canonical
from operia.ml_v4_data import fatura_rows
from operia.recovery_experiment import paddle_candidates

WORKER = Path("runtimes/paddle/ocr_runner.py")
PYTHON = WORKER.parent / ".venv/bin/python"


def compare(directory, manifest, primary):
    names = manifest["splits"]["test"]["documents"]
    seen = Counter()
    selected = set()
    for name in names:
        family = TEMPLATE.fullmatch(name)[1]
        if seen[family] < 2:
            selected.add(name)
        seen[family] += 1
    with gzip.open(primary, "rt", encoding="utf-8") as file:
        predictions = {r["id"]: r for r in json.load(file) if r["id"] in selected}
    if predictions.keys() != selected:
        raise ValueError("Missing matching primary OCR results")
    sizes = {}
    with TemporaryDirectory() as directory_name:
        folder = Path(directory_name)
        jobs = []
        for name, content, *_ in fatura_rows(directory, manifest, "test"):
            if name not in selected:
                continue
            with Image.open(BytesIO(content)) as image:
                sizes[name] = image.size
            path = folder / name
            sha = hashlib.sha256(content).hexdigest()
            if sha != predictions[name]["image_sha256"]:
                raise ValueError("Primary and Paddle image hashes differ")
            path.write_bytes(content)
            jobs.append(dict(id=name, path=str(path), sha256=sha, profile="original", split="test"))
        request, response = folder / "input.json", folder / "output.json"
        request.write_text(json.dumps(jobs))
        subprocess.run([str(PYTHON), str(WORKER), str(request), str(response)], check=True, timeout=240)
        output = json.loads(response.read_text())
    counts = Counter(documents=len(output["rows"]))
    empty = dict(invoice_number=(None, None), date=(None, None))
    for row in output["rows"]:
        item = predictions[row["id"]]["fields"]["invoice_number"]
        if item["truth"] is None:
            continue
        tokens = canonical(row["tokens"], *sizes[row["id"]])
        proposed = paddle_candidates({**row, "tokens": tokens})
        value, box = supplemental_headers(tokens, empty)["invoice_number"]
        can_paddle = any(
            c["field"] == "invoice_number" and c["value"] == item["truth"]
            and any(inside_region(c["box"], region) for region in item["truth_boxes"])
            for c in proposed
        ) or (value == item["truth"] and any(inside_region(box, region) for region in item["truth_boxes"]))
        can_page = any(c["correct"] and c["source"] != "crop" for c in item["candidates"])
        can_crop = any(c["correct"] for c in item["candidates"])
        counts.update(annotated=1, tesseract_page_reachable=can_page,
                      tesseract_with_crops_reachable=can_crop, paddle_reachable=can_paddle,
                      union_reachable=can_crop or can_paddle)
    return dict(counts, ids=sorted(selected), paddle_version=output["paddle"],
                paddleocr_version=output["paddleocr"],
                paddle_ocr_ms_median=median(r["latency_ms"] for r in output["rows"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("private/fatura2"))
    parser.add_argument("--manifest", type=Path, default=Path("reports/ml_v4/fatura2_cohorts.json"))
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = compare(args.directory, json.loads(args.manifest.read_text()), args.primary)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
