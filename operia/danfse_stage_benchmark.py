"""Trace the existing DANFSe extraction path on pinned public captures."""
import argparse
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from math import ceil
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from unittest.mock import patch

from operia import invoice_inference, number_brazil_locator as locator
from operia.dataset import SIZE
from operia.external_header_benchmark import inside_region
from operia.number_brazil_external_benchmark import assess
from operia.number_brazil_latency_benchmark import load_group

GROUPS = ("service_transfer", "service_regression")


def labels(tokens):
    rows = [(locator.fold(text), spans) for text, spans in locator.located_rows(tokens)]
    titles = {m[0].replace("-", "") for text, spans in rows for m in locator.TITLE.finditer(text)
              if locator.evidence(spans, *m.span())[1] < .15 * SIZE[1]}
    access = [box for text, spans in rows for box in locator.matches(text, spans, locator.ACCESS_KEY)]
    seen = dict(title=titles == {"danfse"}, number=False, access_above=False, neighbor=False, lower_label=False,
                complete_signature=False)
    for index, (text, spans) in enumerate(rows):
        for box in locator.matches(text, spans, locator.SERVICE_NUMBER):
            if box[1] >= .265 * SIZE[1]:
                continue
            above = any(key[3] < box[1] for key in access)
            neighboring = any(neighbor[0] > box[2] for neighbor in locator.matches(text, spans, locator.SERVICE_NEIGHBOR))
            below = any(abs(stop[0] - box[0]) <= 2 * (box[3] - box[1])
                        for next_text, next_spans in rows[index + 1:]
                        for stop in locator.matches(next_text, next_spans, locator.SERVICE_BELOW))
            seen["number"] = True
            seen["access_above"] |= above
            seen["neighbor"] |= neighboring
            seen["lower_label"] |= below
            seen["complete_signature"] |= seen["title"] and above and neighboring and below
    return seen


def outcome(item, truth):
    response = dict(status=200, wall_ms=0, fields={"invoice_number": item})
    return assess(response, truth)["outcome"]


def first_loss(truth, decision, runs):
    if truth["number"] is None or decision == "correct_number":
        return decision
    if not runs:
        return "pilot_not_invoked"
    if any(run["ocr_failed"] for run in runs):
        return "ocr_failed"
    if any(run["returned_candidate"] for run in runs):
        return "candidate_rejected_or_incorrect"
    scans = [scan for run in runs for scan in run["scans"]]
    attempts = [attempt for run in runs for attempt in run["attempts"]]
    usable = [attempt for attempt in attempts if attempt["covers_reference"]]
    if usable:
        return "confirmation" if any(attempt["isolated"] for attempt in usable) else "isolation"
    if attempts or any(scan["region"] or scan["complete_signature"] or scan["ambiguous"] for scan in scans):
        return "localization"
    return "missing_labels"


def reference_probe(raster, truth, *, jpeg):
    """Run the ordinary rereader on a padded reference crop as a diagnostic control."""
    left, top, right, bottom = truth["box"]
    height = bottom - top
    region = (max(0, left - .7 * height), max(0, top - .5 * height),
              min(SIZE[0], right + .7 * height), min(SIZE[1], bottom + .5 * height))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "number.png"

        def read(image, psm):
            image.save(path)
            return locator.recognize(path, psm=psm, dpi=300, timeout=locator.BUDGET_SECONDS)["tokens"]

        candidate = locator.reread_region(raster, "danfse", region, read, jpeg_confirmation=jpeg)
    if candidate is None:
        return "abstained"
    return outcome(dict(value=candidate["value"], evidence_box=candidate["box"]), truth)


def trace(content, truth):
    page = {}
    runs = []
    current_run = None
    current_attempt = None
    last_read = None
    route = invoice_inference.route
    locate, inspect = locator.locate_and_read, locator.inspect_header
    recognize, reread, isolate = locator.recognize, locator.reread_region, locator.isolate_word

    def capture_route(*args, **kwargs):
        doc = route(*args, **kwargs)
        page.update(doc)
        return doc

    def capture_locate(*args, **kwargs):
        nonlocal current_run
        current_run = dict(service_header=kwargs.get("service_header", False), scans=[], attempts=[], ocr_failed=False)
        runs.append(current_run)
        try:
            candidate = locate(*args, **kwargs)
            current_run["returned_candidate"] = candidate is not None
            return candidate
        finally:
            current_run = None

    def capture_ocr(path, *, psm, **kwargs):
        nonlocal last_read
        last_read = psm
        try:
            return recognize(path, psm=psm, **kwargs)
        except (OSError, SubprocessError):
            current_run["ocr_failed"] = True
            raise

    def capture_inspect(tokens):
        ambiguous, location = inspect(tokens)
        if current_run is not None:
            current_run["scans"].append(dict(psm=last_read, ambiguous=ambiguous,
                                             region=location is not None, **labels(tokens)))
        return ambiguous, location

    def capture_reread(raster, kind, region, read, **kwargs):
        nonlocal current_attempt
        current_attempt = dict(kind=kind, covers_reference=inside_region(truth["box"], region), isolated=False, reads=[])
        current_run["attempts"].append(current_attempt)

        def capture_word(image, psm):
            tokens = read(image, psm)
            threshold = {7: 55, 8: 25, 10: 55}[psm]
            value = locator.digit_word(tokens, kind, threshold, confirming=psm != 7)
            current_attempt["reads"].append(dict(psm=psm, tokens=len(tokens), eligible=value is not None,
                                                 exact=value is not None and value == truth["number"]))
            return tokens

        try:
            candidate = reread(raster, kind, region, capture_word, **kwargs)
            current_attempt["confirmed"] = candidate is not None
            return candidate
        finally:
            current_attempt = None

    def capture_isolate(*args):
        result = isolate(*args)
        current_attempt["isolated"] = result is not None
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(invoice_inference, "route", capture_route))
        for name, hook in (("locate_and_read", capture_locate), ("inspect_header", capture_inspect),
                           ("recognize", capture_ocr), ("reread_region", capture_reread), ("isolate_word", capture_isolate)):
            stack.enter_context(patch.object(locator, name, hook))
        result = invoice_inference.inference(content, mode="ocr", inspect_text=False, number_label_review=True,
                                             number_header_review=True, number_brazil_review=True)
    final = outcome(result["fields"]["invoice_number"], truth)
    reference = None
    if truth["number"] is not None and final != "correct_number":
        reference = reference_probe(page["raster"], truth, jpeg=content.startswith(b"\xff\xd8\xff"))
    return dict(id=truth["id"], profile=truth["profile"], sha256=hashlib.sha256(content).hexdigest(),
                page_hint=locator.brazil_header_hint(page["tokens"]), page_labels=labels(page["tokens"]),
                outcome=final, first_loss=first_loss(truth, final, runs), runs=runs, reference_probe=reference)


def run(root, groups):
    invoice_inference.artifacts("logistic")
    report = {}
    for group in groups:
        rows = [trace(content, truth) for content, truth in load_group(root, group)]
        report[group] = dict(rows=rows, summary={
            name: dict(Counter(row["first_loss"] for row in rows if row["profile"] == name))
            for name in sorted({row["profile"] for row in rows})
        })
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.root, args.groups), indent=2) + "\n")
