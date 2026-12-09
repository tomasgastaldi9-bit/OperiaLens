"""Paired JPEG factor experiment on a fixed training-only sample."""
import gzip
import itertools
import json
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from operia.audit_ocr import Configuration, aggregate, load_frozen, measure, read
from operia.dataset import SIZE, generate, write_json
from operia.audit_dataset import degrade_v2, render_v2
from operia.pilot import PROFILES

BASE = "5f908f768113c05e5b6919c9588c9bb8345c5b8e"
OUT = Path("reports/session05")
SOURCE = Path("data/pilot_v2")
TRAIN_IDS = frozenset(range(9))


def historical(name):
    return subprocess.check_output(["git", "show", f"{BASE}:reports/session41/{name}"])


def inputs():
    manifest = gzip.decompress(historical("v2_manifest.json.gz"))
    rows = json.loads(manifest)
    if not SOURCE.exists():
        specs = [(r["original"], r["family"], r["split"]) for r in rows if r["profile"] == "clean"]
        generate(SOURCE, specs, PROFILES, True, renderer=render_v2, degradation=degrade_v2)
    return load_frozen(SOURCE, manifest)


def simulate(gray, blur, downsample, jpeg):
    if blur:
        gray = cv2.GaussianBlur(gray, (5, 5), .9)
    if downsample:
        gray = cv2.resize(gray, (SIZE[0]//2, SIZE[1]//2), interpolation=cv2.INTER_AREA)
    if jpeg:
        ok, encoded = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 27])
        if not ok:
            raise OSError("JPEG encoding failed")
        gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(gray, SIZE) if downsample else gray


def local_contrast(gray):
    """Apply CLAHE only near detected small dark components, without reference boxes."""
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 25, 8)
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    small = ((stats[:, cv2.CC_STAT_HEIGHT] >= 3) & (stats[:, cv2.CC_STAT_HEIGHT] <= 15)
             & (stats[:, cv2.CC_STAT_WIDTH] <= 40))
    small[0] = False
    near = cv2.dilate(small[components].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return np.where(near, enhanced, gray)


def run():
    cv2.setNumThreads(1)
    manifest = inputs()
    sample = [r for r in manifest if r["split"] == "train" and r["original"] in TRAIN_IDS and r["profile"] == "clean"]
    assert len(sample) == len(TRAIN_IDS)
    config = Configuration(**json.loads(historical("training_grid.json"))["winner"])
    grid = [("factorial", f"{int(b)}{int(d)}{int(j)}", (b, d, j), 1, False)
            for b, d, j in itertools.product((False, True), repeat=3)]
    grid += [("compound_grid", name, (True, True, True), scale, local)
             for name, scale, local in (("frozen_setting", 1, False), ("scale_2x", 2, False),
                                        ("local_contrast", 1, True), ("local_contrast_2x", 2, True))]

    def process(task):
        record, (experiment, name, flags, scale, local) = task
        gray = cv2.imread(str(SOURCE / record["file"]), cv2.IMREAD_GRAYSCALE)
        prepared = simulate(gray, *flags)
        if all(flags):
            original = cv2.imread(str(SOURCE / record["file"].replace("_clean", "_jpeg_low_resolution")), 0)
            assert np.array_equal(original, prepared), "Compound must reproduce the frozen profile"
        if local:
            prepared = local_contrast(prepared)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "diagnostic.png"
            if not cv2.imwrite(str(path), prepared):
                raise OSError(path)
            ocr = read(path, replace(config, scale=scale))
        return dict(id=record["id"], experiment=experiment, setting=name, **measure(record, ocr))

    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(process, itertools.product(sample, grid)))
    groups = defaultdict(list)
    for page in pages:
        groups[(page["experiment"], page["setting"])].append(page["row_order"])
    summary = defaultdict(dict)
    for (experiment, setting), scores in groups.items():
        summary[experiment][setting] = aggregate(scores)
    effects = {}
    for i, factor in enumerate(("blur", "downsample", "jpeg")):
        cells = summary["factorial"]
        effects[factor] = {metric: sum(cells[k[:i] + "1" + k[i+1:]][metric] - cells[k][metric]
                                      for k in cells if k[i] == "0") / 4
                           for metric in ("cer_micro", "wer_micro")}
    result = dict(source_commit=BASE, split="train", originals=sorted(TRAIN_IDS),
                  settings={"blur_sigma": .9, "downsample": .5, "jpeg_quality": 27},
                  summary=summary, mean_paired_factor_effects=effects, pages=pages)
    write_json(OUT / "jpeg_study.json", result)
    return result


if __name__ == "__main__":
    run()
