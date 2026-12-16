"""Experimental locator for an invoice identifier in a separate cell."""
import re

from operia.ml_v4_candidates import crop_value
from operia.public_invoice_benchmark import evidence, located_rows

LABEL = re.compile(r"(?<!\w)invoice\s+(?:number\b|id\b|no\b\.?|#)(?:\s*:)?(?=\s|$)", re.I)
PO = re.compile(r"\bpurchase\s+order\b|\bp\.?\s*o\.?(?=$|[\s:#/-]|\d)", re.I)
DATE = re.compile(r"(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})")
ISSUE_DATE = re.compile(r"(?<!\w)(?:issue|invoice) date\s*:?\s+(?P<value>[\d/-]+)(?=\s|$)", re.I)
PO_CODE = re.compile(r"p[o0][-/]\d", re.I)
OCR_FRAGMENT = re.compile(r"[A-Za-z0-9(),\[\]|]+")


def column_parts(rows):
    labels = []
    for line, spans in rows:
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
    if value is None or DATE.fullmatch(value):
        return None
    return anchor, {"value": value, "box": box}, right


def locate_column_number(tokens):
    parts = column_parts(located_rows(tokens))
    if parts is None:
        return None
    _, candidate, right = parts
    if any(c.isdigit() for token in right for c in token["text"]):
        return None
    return candidate


def noisy_label_cell(right):
    if len(right) < 2:
        return False
    for token in right:
        text = token["text"]
        digits = sum(c.isdigit() for c in text)
        if digits and (
            digits > 2 or not any(c.isalpha() for c in text) or crop_value("invoice_number", text)
            or not OCR_FRAGMENT.fullmatch(text) or token["confidence"] >= 80
        ):
            return False
    return True


def aligned_issue_date(rows, anchor, number):
    height = anchor[3] - anchor[1]
    for line, spans in rows:
        for match in ISSUE_DATE.finditer(line):
            if not DATE.fullmatch(match["value"]):
                continue
            label = evidence(spans, match.start(), match.start("value"))
            box = evidence(spans, *match.span("value"))
            if (0 < label[1] - anchor[1] <= 6 * height
                    and abs(label[0] - anchor[0]) <= 2 * height
                    and abs((box[0] + box[2]) - (number[0] + number[2])) <= 4 * height
                    and box[0] - label[2] >= 2 * height):
                return True
    return False


def locate_aligned_column_number(tokens):
    """Recover a value when the neighboring date confirms the data column."""
    rows = list(located_rows(tokens))
    parts = column_parts(rows)
    if parts is None:
        return None
    anchor, candidate, right = parts
    if PO_CODE.match(candidate["value"]) or not noisy_label_cell(right):
        return None
    if not aligned_issue_date(rows, anchor, candidate["box"]):
        return None
    return candidate
