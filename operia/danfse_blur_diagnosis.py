"""Measure label localization and number reading under combined capture degradation."""
import argparse
import hashlib
import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageFilter

from operia import number_brazil_locator as locator
from operia.danfse_photo_holdout import MANIFEST, load, projected_truth
from operia.danfse_stage_benchmark import labels, outcome, reference_probe
from operia.dataset import degrade
from operia.invoice_io import image_page, pdf_page
from operia.number_brazil_latency_benchmark import load_group
from operia.number_brazil_worker_benchmark import extra_jpeg
from operia.number_locale_benchmark import png


def capture_weasy(root):
    # The WeasyPrint annotations are already in canonical coordinates.
    for pdf, truth in load_group(root, "service_transfer"):
        if truth["profile"] != "pdf":
            continue
        with pdf_page(pdf, inspect_text=False) as (image, _, _):
            width, height = image.size
            x_axis, y_axis = locator.SIZE

            def pixels(box):
                return [v * d / a for v, d, a in zip(box, (width, height) * 2, (x_axis, y_axis) * 2)]

            original = {**truth, "box": pixels(truth["box"]),
                        "access": [pixels(box) for box in truth["access"]],
                        "other_number_boxes": [pixels(box) for box in truth["other_number_boxes"]]}
            warped, matrix = degrade(np.asarray(image), "perspective", 0)
            blurred = Image.fromarray(cv2.GaussianBlur(warped, (5, 5), 1.1))
            reference = projected_truth(original, image.size, matrix=matrix)
            yield extra_jpeg(png(blurred)), {**reference, "profile": "perspective_blur_53"}


def probe(content, truth):
    raster = image_page(content)
    crop = raster.crop((0, 0, raster.width, ceil(.182 * raster.height)))

    def enlarged(image, scale):
        return image.resize((image.width * scale, image.height * scale), Image.Resampling.LANCZOS)

    start = perf_counter()
    plain = enlarged(crop, 3)
    restored = {count: locator.restore_service_crop(crop, iterations=count) for count in (4, 8)}
    views = {
        "plain_2": (enlarged(crop, 2), 2, None),
        "unsharp_3": (plain.filter(ImageFilter.UnsharpMask(radius=1.5, percent=180, threshold=2)), 3, None),
        "deconv_4": (enlarged(restored[4], 3), 3, restored[4]),
        "deconv_8": (enlarged(restored[8], 3), 3, restored[8]),
    }
    preparation_ms = round((perf_counter() - start) * 1000, 2)
    scans = []
    with TemporaryDirectory() as folder:
        path = Path(folder) / "region.png"

        def read(image, mode):
            image.save(path)
            return locator.recognize(path, psm=mode, dpi=300, timeout=5)["tokens"]

        for name, (image, scale, corrected) in views.items():
            word_rasters = {"original": raster}
            if corrected is not None:
                restored_raster = raster.copy()
                restored_raster.paste(corrected, (0, 0))
                word_rasters["restored"] = restored_raster
            for mode in (6, 11):
                start = perf_counter()
                raw = read(image, mode)
                elapsed = round((perf_counter() - start) * 1000, 2)
                tokens = locator.canonical(raw, raster.width * scale, raster.height * scale)
                ambiguous, location = locator.inspect_header(tokens)
                reads = {}
                if location and location[0] == "danfse" and not ambiguous:
                    for variant, word_raster in word_rasters.items():
                        candidate = (locator.reread_region(word_raster, *location, read, service_band=True)
                                     or locator.reread_region(word_raster, *location, read, jpeg_confirmation=True))
                        field = dict(value=candidate["value"], evidence_box=candidate["box"]) if candidate else {
                            "value": None, "evidence_box": None,
                        }
                        reads[variant] = outcome(field, truth)
                if name == "deconv_4" and mode == 6:
                    disputed, padded = locator.inspect_header(tokens, restored_service=True)
                    if (not disputed and padded and padded[0] == "danfse"
                            and padded[1][3] <= crop.height / raster.height * locator.SIZE[1]):
                        candidate = locator.reread_region(word_rasters["restored"], *padded, read, jpeg_confirmation=True)
                        field = dict(value=candidate["value"], evidence_box=candidate["box"]) if candidate else {
                            "value": None, "evidence_box": None,
                        }
                        reads["restored_margin"] = outcome(field, truth)
                scans.append(dict(view=name, psm=mode, ms=elapsed, ambiguous=ambiguous, labels=labels(tokens),
                                  region=bool(location and location[0] == "danfse"), reads=reads))
    reference = reference_probe(raster, truth, jpeg=True) if truth["number"] is not None else None
    return dict(id=truth["id"], sha256=hashlib.sha256(content).hexdigest(), has_number=truth["number"] is not None,
                preparation_ms=preparation_ms, scans=scans, reference_probe=reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rendered", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Root for the pinned WeasyPrint PDFs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    go = ((content, truth) for content, truth in load(args.source, args.rendered, MANIFEST)
          if truth["profile"] == "perspective_blur_53")
    groups = {"go": go, "weasyprint": capture_weasy(args.root)}
    result = {name: [probe(content, truth) for content, truth in samples] for name, samples in groups.items()}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
