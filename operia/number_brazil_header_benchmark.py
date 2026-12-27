"""Measure DANFE JPEG header localization separately from number confirmation."""
import argparse
import hashlib
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageOps

from operia.invoice_io import canonical, image_page
from operia.number_brazil_external_benchmark import load
from operia.number_brazil_locator import (
    focused_danfe_region, focused_danfe_tokens, inspect_header, locate_marked_jpeg, reread_region,
)
from operia.ocr import recognize
from operia.pilot import overlap

PROFILES = ("jpeg_64", "jpeg_53", "partial")
METHODS = (
    "full_gray", "full_contrast", "full_otsu", "focused_explicit", "focused_notice", "focused_reconfirmed", "marked_thin",
)


def transform(image, method):
    if method == "full_contrast":
        return ImageOps.autocontrast(image, cutoff=.4)
    if method == "full_otsu":
        _, binary = cv2.threshold(np.asarray(image), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return Image.fromarray(binary)
    return image


def locate(raster, read, method):
    if method == "marked_thin":
        region = locate_marked_jpeg(raster, read)
        return [("danfe", region)] if region is not None else []
    if method.startswith("focused"):
        tokens = focused_danfe_tokens(raster, read)
        if method in ("focused_notice", "focused_reconfirmed"):
            region = focused_danfe_region(tokens)
            return [("danfe", region)] if region is not None else []
        _, region = inspect_header(tokens)
        return [region] if region is not None else []
    clipped = raster.crop((0, 0, raster.width, ceil(.285 * raster.height)))
    enlarged = clipped.resize((clipped.width*2, clipped.height*2), Image.Resampling.LANCZOS)
    prepared = transform(enlarged, method)
    regions = []
    for psm in (11, 6):
        tokens = canonical(read(prepared, psm), raster.width*2, raster.height*2)
        ambiguous, region = inspect_header(tokens)
        if ambiguous:
            return []
        if region is not None and region not in regions:
            regions.append(region)
    return regions


def evaluate(item):
    data, truth = item
    raster = image_page(data)
    results = {}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "header.png"

        def read(image, psm):
            image.save(path)
            return recognize(path, psm=psm, dpi=300, timeout=5)["tokens"]

        for method in METHODS:
            regions = locate(raster, read, method)
            candidate = next((value for kind, box in regions if (value := reread_region(
                raster, kind, box, read, jpeg_confirmation=True,
                focused_danfe=method in ("focused_reconfirmed", "marked_thin"),
            ))), None)
            if method == "marked_thin" and candidate and len(candidate["value"]) != 9:
                candidate = None
            correct = bool(candidate and candidate["value"] == truth["number"] and overlap(candidate["box"], truth["box"]))
            results[method] = dict(regions=len(regions), localized=truth["box"] is not None
                                   and any(overlap(box, truth["box"]) for _, box in regions),
                                   correct=correct, incorrect=bool(candidate and not correct))
    return dict(id=truth["id"], profile=truth["profile"], expected=truth["number"] is not None,
                sha256=hashlib.sha256(data).hexdigest(), **results)


def run(root, manifest):
    docs = [evaluate(item) for item in load(root, manifest) if item[1]["profile"] in PROFILES]
    summary = {method: {metric: sum(row[method][metric] for row in docs)
                        for metric in ("localized", "correct", "incorrect")} for method in METHODS}
    return dict(documents=docs, expected=sum(row["expected"] for row in docs), methods=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.root, args.manifest), indent=2) + "\n")
