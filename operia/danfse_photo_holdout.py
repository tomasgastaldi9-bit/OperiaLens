"""Evaluate frozen DANFSe rules on an independent Go renderer and degraded captures."""
import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import cv2
import numpy as np
from PIL import Image

from operia.dataset import degrade, transform
from operia.invoice_io import canonical_box, pdf_page
from operia.number_brazil_latency_benchmark import compare, replay, summarize
from operia.number_brazil_worker_benchmark import ROOT, extra_jpeg
from operia.number_locale_benchmark import png

RENDERER = "e9a915d6243ecdc221cb54ec607c09e237062eb2"
BASE = "67320d44defd41ec95e51147a20f990df8a83cf9"
CANDIDATE = "102646177e5ea1f61ef12a29e9fea255f0275e09"
MANIFEST = ROOT / "reports/ml_v4/invoice_number_danfse_photo_holdout_manifest.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(data, expected):
    if sha(data) != expected:
        raise ValueError("Input does not match the frozen manifest")
    return data


def ink_box(raster, box):
    ys, xs = np.nonzero(np.asarray(raster.crop(tuple(box))) < 160)
    if not len(xs):
        raise ValueError("Reference token has no visible ink")
    return [box[0] + int(xs.min()), box[1] + int(ys.min()),
            box[0] + int(xs.max()) + 1, box[1] + int(ys.max()) + 1]


def annotate(raster, tokens, xml, name):
    info = ElementTree.fromstring(xml).find(".//{*}infNFSe")
    number = info.findtext("{*}nNFSe")
    key = info.attrib["Id"][3:]
    access = [token["box"] for token in tokens if token["text"] == key]
    if not access:
        raise ValueError(f"Access key absent from PDF for {name}")
    key_box = min(access, key=lambda box: box[1])
    # The two published layouts place the primary number in the upper left, immediately below the key.
    cell = [token for token in tokens if token["box"][0] < .08 * raster.width
            and key_box[3] < token["box"][1] < .10 * raster.height
            and (token["text"].isdigit() or token["text"] == "-")]
    expected = number if number is not None else "-"
    if len(cell) != 1 or cell[0]["text"] != expected:
        raise ValueError(f"XML and visible PDF cell disagree for {name}")
    box = ink_box(raster, cell[0]["box"])
    duplicates = [ink_box(raster, token["box"]) for token in tokens
                  if number is not None and token is not cell[0] and token["text"] == number]
    return dict(id=name, number=number, box=box, access=access, other_number_boxes=duplicates)


def projected_truth(truth, size, *, matrix=None, bottom=None, absent=False):
    width, height = size
    height = bottom if bottom is not None else height

    def project(box):
        if matrix is not None:
            box = transform([{"box": box}], matrix)[0]["box"]
        return canonical_box(box, width, height)

    box = None if absent else project(truth["box"])
    if not absent and not box:
        raise ValueError("Visible number must retain a valid reference box")
    return dict(truth, number=None if absent else truth["number"], box=box,
                access=[item for box in truth["access"] if (item := project(box))],
                other_number_boxes=[item for box in truth["other_number_boxes"] if (item := project(box))])


def variants(pdf, raster, truth, *, include_opposite_perspective=False):
    raw = png(raster)
    absent = truth["number"] is None
    same = projected_truth(truth, raster.size, absent=absent)

    def item(content, profile, reference):
        return content, dict(reference, profile=profile)

    yield item(pdf, "pdf", same)
    yield item(extra_jpeg(raw), "jpeg_53", same)

    pixels = np.asarray(raster)
    softened = Image.fromarray(cv2.GaussianBlur(pixels, (5, 5), 1.1))
    yield item(extra_jpeg(png(softened), scale=.64, quality=50), "blur", same)

    warped, matrix = degrade(pixels, "perspective", 0)
    projected = projected_truth(truth, raster.size, matrix=matrix, absent=absent)
    yield item(extra_jpeg(png(Image.fromarray(warped)), scale=.64, quality=50), "perspective", projected)

    soft_warp = Image.fromarray(cv2.GaussianBlur(warped, (5, 5), 1.1))
    yield item(extra_jpeg(png(soft_warp)), "perspective_blur_53", projected)

    if not absent:
        _, top, _, bottom = truth["box"]
        cutoff = (top + bottom) // 2
        partial = projected_truth(truth, raster.size, bottom=cutoff, absent=True)
        if not top < cutoff < bottom or not partial["access"] or partial["other_number_boxes"]:
            raise ValueError("Cut must retain the key and truncate the only visible invoice number")
        cropped = raster.crop((0, 0, raster.width, cutoff))
        yield item(extra_jpeg(png(cropped), scale=.64, quality=50), "partial", partial)

    if include_opposite_perspective:
        flipped, matrix = degrade(np.fliplr(pixels), "perspective", 0)
        mirror = np.array([[-1, 0, raster.width - 1], [0, 1, 0], [0, 0, 1]], dtype=float)
        inverse_direction = mirror @ matrix @ mirror
        opposite = Image.fromarray(np.fliplr(flipped))
        reference = projected_truth(truth, raster.size, matrix=inverse_direction, absent=absent)
        yield item(extra_jpeg(png(opposite), scale=.64, quality=50), "perspective_opposite", reference)
        if not absent:
            boxes = transform([{"box": truth["box"]}, *({"box": box} for box in truth["access"])],
                              inverse_direction)
            _, top, _, bottom = boxes[0]["box"]
            cutoff = (top + bottom) // 2
            key_bottom = min(entry["box"][3] for entry in boxes[1:])
            partial = projected_truth(truth, raster.size, matrix=inverse_direction, bottom=cutoff, absent=True)
            if not key_bottom < top < cutoff < bottom or partial["other_number_boxes"]:
                raise ValueError("Perspective cut must retain the key and truncate the invoice number")
            crop = opposite.crop((0, 0, raster.width, cutoff))
            yield item(extra_jpeg(png(crop), scale=.64, quality=50), "partial_perspective", partial)


def load(source, rendered, manifest, *, include_opposite_perspective=False):
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if revision != RENDERER:
        raise ValueError("Unexpected upstream renderer revision")
    tasks = []
    sources = set()
    for sample in json.loads(manifest.read_text()):
        name = sample["id"]
        xml = checked((source / "testdata" / f"{name}.xml").read_bytes(), sample["xml_sha256"])
        pdf = (rendered / f"{name}.pdf").read_bytes()
        with pdf_page(pdf) as (raster, tokens, _):
            fingerprint = sample["raster_sha256"]
            checked(png(raster), fingerprint)
            if fingerprint in sources:
                raise ValueError("Duplicate source rendering")
            sources.add(fingerprint)
            truth = annotate(raster, tokens, xml, name)
            tasks.extend(variants(pdf, raster, truth, include_opposite_perspective=include_opposite_perspective))
    if len({sha(data) for data, _ in tasks}) != len(tasks):
        raise ValueError("Duplicate HTTP input")
    return tasks


def evaluate(tasks, before, candidate, rounds):
    comparisons = []
    for i in range(rounds):
        order = [("before", before), ("after", candidate)]
        if i % 2:
            order.reverse()
        runs = {stage: replay(repository, tasks) for stage, repository in order}
        rows = compare(tasks, runs["before"][0], runs["after"][0])
        comparisons.append(dict(rows=rows, metrics={stage: value[1] for stage, value in runs.items()}))
    rows = [row for comparison in comparisons for row in comparison["rows"]]
    profiles = dict.fromkeys(row["profile"] for row in rows)

    def summaries(items):
        return {arm: summarize(items, arm) for arm in ("before", "after")}

    return dict(total=summaries(rows), rounds=comparisons,
                by_profile={profile: summaries([r for r in rows if r["profile"] == profile]) for profile in profiles})


def archive(revision, parent):
    destination = parent / revision[:7]
    destination.mkdir()
    with subprocess.Popen(["git", "-C", ROOT, "archive", revision], stdout=subprocess.PIPE) as process:
        with tarfile.open(fileobj=process.stdout, mode="r|") as snapshot:
            snapshot.extractall(destination, filter="data")
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, process.args)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rendered", type=Path, required=True)
    parser.add_argument("--rounds", type=int, choices=(1, 2), default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = load(args.source, args.rendered, MANIFEST)
    with TemporaryDirectory(dir=args.output.resolve().parent) as folder:
        before, candidate = (archive(revision, Path(folder)) for revision in (BASE, CANDIDATE))
        report = evaluate(tasks, before, candidate, args.rounds)
    metadata = dict(renderer_commit=RENDERER, baseline_commit=BASE, candidate_commit=CANDIDATE)
    args.output.write_text(json.dumps({**metadata, **report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
