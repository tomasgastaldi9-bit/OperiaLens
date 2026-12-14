"""Build an experimental pool of OCR readings with grounded crop provenance."""
from collections import Counter
from itertools import islice
from pathlib import Path
import re
from statistics import median
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from time import perf_counter

from operia.date_reread import date_crop
from operia.extraction import AMOUNT, normalize
from operia.header_policy_experiment import supplemental_headers
from operia.ocr import recognize
from operia.public_invoice_benchmark import evidence, located_rows

FIELDS = ("invoice_number", "subtotal", "tax", "total")
MAX_CROPS_PER_FIELD = 2
HEADINGS = re.compile(
    r"\b(net before adjustment|subtotal|sales tax|tax amount|amount due|grand total)\b", re.I
)
HEADING_FIELDS = {
    "net before adjustment": "subtotal", "subtotal": "subtotal",
    "sales tax": "tax", "tax amount": "tax",
    "amount due": "total", "grand total": "total",
}


def agree(item):
    supported = [
        candidate for candidate in item["candidates"]
        if candidate["source"] == "crop" and candidate["box"] is not None
        and candidate["value"] == candidate["anchor_value"]
    ]
    return supported[0] if len({c["value"] for c in supported}) == 1 else None


def read_crop(crop):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "crop.png"
        crop.save(path)
        return recognize(path, psm=7, dpi=300)


def crop_value(field, raw):
    value = normalize(field, raw)
    if field == "invoice_number" and value is not None and not any(c.isdigit() for c in value):
        return None
    return value


def column_amounts(tokens):
    """Associate a complete header and the next amount row by column position."""
    if not tokens:
        return {}
    height = median(t["box"][3] - t["box"][1] for t in tokens)
    rows = list(located_rows(tokens))
    found = {}
    for (heading, header_spans), (line, value_spans) in zip(rows, rows[1:]):
        labels = [
            (HEADING_FIELDS[match[0].lower()], evidence(header_spans, *match.span()))
            for match in HEADINGS.finditer(heading)
        ]
        if {field for field, _ in labels} != {"subtotal", "tax", "total"} or len(labels) != 3:
            continue
        amounts = list(AMOUNT.finditer(line))
        if len(amounts) != 3:
            continue
        readings = []
        for (field, header), match in zip(labels, amounts, strict=True):
            box = evidence(value_spans, *match.span())
            if abs(box[0] - header[0]) > 3 * height or not 0 < box[1] - header[1] <= 4 * height:
                break
            readings.append((field, dict(
                field=field, value=normalize(field, match[0]), box=box, source="column",
                confidence=None, label_edits=0, rule_rejection=None,
            )))
        if len(readings) == 3:
            for field, candidate in readings:
                found.setdefault(field, []).append(candidate)
    return found


def build_pool(output, document, fields=FIELDS, *, read=read_crop):
    """Re-read value boxes anchored by a serving rule or an explicit header."""
    start = perf_counter()
    baselines = {
        name: (output["fields"][name]["value"], output["fields"][name]["evidence_box"])
        for name in ("invoice_number", "date")
    }
    header_number = supplemental_headers(document["tokens"], baselines)["invoice_number"]
    columns = column_amounts(document["tokens"]) if any(f in FIELDS[1:] for f in fields) else {}
    records = {}
    errors = Counter()
    for field in fields:
        base = output["fields"][field]
        page = [dict(item, source="page") for item in output["candidates"] if item["field"] == field]
        page.extend(columns.get(field, ()))
        selected = next((item for item in page if item["value"] == base["value"]
                         and item["box"] == base["evidence_box"]), None)
        if selected is None and base["value"] is not None and base["evidence_box"] is not None:
            selected = dict(field=field, value=base["value"], box=base["evidence_box"], source="page",
                            confidence=None, label_edits=None, rule_rejection=None)
            page.append(selected)

        anchors = sorted((item for item in page if item["rule_rejection"] is None and item["box"]),
                         key=lambda item: (item["label_edits"] is None, item["label_edits"] or 0,
                                           -(item["confidence"] or 0)))
        if field == "invoice_number" and header_number[0] is not None and header_number[1] is not None:
            header = dict(field=field, value=header_number[0], box=header_number[1], source="header",
                          confidence=None, label_edits=0, rule_rejection=None)
            page.append(header)
            anchors.insert(0, header)
        if selected is not None and selected["box"] is not None:
            anchors.insert(0, selected)

        unique_boxes = {}
        for anchor in anchors:
            unique_boxes.setdefault(tuple(anchor["box"]), anchor)
        localized = []
        for anchor in islice(unique_boxes.values(), MAX_CROPS_PER_FIELD):
            crop = date_crop(document["raster"], anchor["box"])
            if crop is None:
                errors["invalid_box"] += 1
                continue
            try:
                result = read(crop)
            except (OSError, SubprocessError):
                errors["ocr_failed"] += 1
                continue
            value = crop_value(field, result["text"])
            if value is None:
                errors["invalid_value"] += 1
                continue
            confidences = [t["confidence"] for t in result["tokens"]]
            localized.append(dict(
                field=field, value=value, box=anchor["box"], source="crop",
                confidence=min(confidences) if confidences else None,
                label_edits=anchor["label_edits"], rule_rejection=anchor["rule_rejection"],
                anchor_value=anchor["value"], anchor_source=anchor["source"],
            ))
        records[field] = dict(baseline=base["value"], baseline_box=base["evidence_box"],
                              candidates=page + localized)
    return records, dict(errors), (perf_counter() - start) * 1000
