"""Experimental locator for an invoice identifier in a separate cell."""
import re

from operia.ml_v4_candidates import crop_value
from operia.public_invoice_benchmark import evidence, located_rows

LABEL = re.compile(r"(?<!\w)invoice\s+(?:number\b|id\b|no\b\.?|#)(?:\s*:)?(?=\s|$)", re.I)
PO = re.compile(r"\bpurchase\s+order\b|\bp\.?\s*o\.?(?=$|[\s:#/-]|\d)", re.I)
DATE = re.compile(r"(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})")


def locate_column_number(tokens):
    labels = []
    for line, spans in located_rows(tokens):
        labels.extend((line, spans, match) for match in LABEL.finditer(line))
    if len(labels) != 1:
        return None
    line, spans, label = labels[0]
    if PO.search(line) or not any(start == label.start() for start, _, _ in spans):
        return None
    if any(start < label.end() < end for start, end, _ in spans):
        return None
    anchor = evidence(spans, *label.span())
    height = anchor[3] - anchor[1]
    following = [token for start, _, token in spans if start >= label.end()]
    if len(following) < 2:
        return None
    value_token, *right = following
    box = value_token["image_box"]
    if box[0] - anchor[2] < 2 * height or right[0]["image_box"][0] - box[2] < 2 * height:
        return None
    vertical = min(anchor[3], box[3]) - max(anchor[1], box[1])
    if vertical < .5 * min(height, box[3] - box[1]):
        return None
    value = crop_value("invoice_number", value_token["text"])
    if value is None or DATE.fullmatch(value) or any(c.isdigit() for t in right for c in t["text"]):
        return None
    return {"value": value, "box": box}
