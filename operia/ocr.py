"""Run Tesseract and measure character and word error rates."""
import csv
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2

from operia.dataset import write_json

METHODS = ("original", "gray", "otsu", "clahe")
OPTIONS = ("-l", "eng", "--oem", "1", "--psm", "3")


def distance(left, right):
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        next_row = [i]
        for j, b in enumerate(right, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j-1] + (a != b)))
        row = next_row
    return row[-1]


def recognize(path, method="original", *, psm=3, dpi=None, timeout=None, language="eng", tessdata=None):
    start = perf_counter()
    encoded = path.read_bytes()
    if method != "original":
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if method == "otsu":
            gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        elif method == "clahe":
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        encoded = cv2.imencode(".png", gray)[1].tobytes()
    options = ["-l", language, "--oem", "1", "--psm", str(psm)]
    if tessdata is not None:
        options.extend(["--tessdata-dir", str(tessdata), "-c", "tessedit_create_tsv=1"])
    if dpi is not None:
        options.extend(["--dpi", str(dpi)])
    if tessdata is None:
        options.append("tsv")
    data = subprocess.run(["tesseract", "stdin", "stdout", *options], input=encoded,
                          capture_output=True, check=True, timeout=timeout,
                          env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    tokens, lines = parse_tsv(data.stdout)
    return dict(text="\n".join(" ".join(words) for words in lines.values()),
                tokens=tokens, latency_ms=(perf_counter() - start) * 1000)


def parse_tsv(data):
    tokens = []
    lines = defaultdict(list)
    for row in csv.DictReader(data.decode().splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] != "5" or not row["text"].strip():
            continue
        x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
        line = tuple(int(row[k]) for k in ("page_num", "block_num", "par_num", "line_num"))
        word = row["text"]
        lines[line].append(word)
        tokens.append(dict(text=word, box=[x, y, x+w, y+h], confidence=float(row["conf"]), line=line))
    return tokens, lines


def benchmark():
    root = Path("data/baseline")
    records = json.loads((root / "manifest.json").read_text())
    results = []
    groups = defaultdict(list)
    for record in records:
        reference = " ".join(record["reference"].split())
        for method in METHODS:
            result = recognize(root / record["file"], method)
            predicted = " ".join(result["text"].split())
            row = dict(id=record["id"], profile=record["profile"], method=method,
                       cer=distance(reference, predicted) / len(reference),
                       wer=distance(reference.split(), predicted.split()) / len(reference.split()), **result)
            results.append(row)
            groups[(record["profile"], method)].append(row)
    summary = {
        "evaluations": len(results),
        "version": subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0],
        "options": list(OPTIONS),
        "eng_data": subprocess.check_output(["tesseract", "--list-langs"], text=True).splitlines()[0],
        "means": {f"{profile}/{method}": {k: round(mean(r[k] for r in group), 5)
                                         for k in ("cer", "wer", "latency_ms")}
                  for (profile, method), group in groups.items()},
    }
    write_json(Path("reports/ocr.json"), summary)
    write_json(Path("reports/ocr_runs.json"), results)
    return summary
