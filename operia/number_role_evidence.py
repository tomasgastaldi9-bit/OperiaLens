"""Recognize OCR evidence for labels and values that can be mistaken for invoice numbers."""
import re

from operia.header_policy_experiment import DATE_LABEL, DATE_VALUE, ID_VALUE
from operia.number_column_locator import LABEL as INVOICE_NUMBER_LABEL
from operia.pilot import overlap
from operia.public_invoice_benchmark import evidence, located_rows

PO_LABEL = re.compile(
    # Serif P.O. was read as RO. by Tesseract. Accept that form only with a following value.
    r"(?<!\w)(?:purchase\s+order|p\.?\s*o\.?|ro\.)(?=$|\s|[:#])"
    r"(?:\s+(?:number\b|id\b|no\b\.?))?\s*[:#]?\s*",
    re.IGNORECASE,
)
REFERENCE_LABEL = re.compile(r"(?<!\S)(?:(?P<prefix>customer) )?(?P<word>reference:?)(?!\S)", re.IGNORECASE)
ROLE_PATTERNS = (
    ("invoice_number_is_date", DATE_LABEL, DATE_VALUE),
    ("invoice_number_is_purchase_order", PO_LABEL, ID_VALUE),
)


def compact(value):
    return "".join(value.split()).casefold()


def reference_label_evidence(text, spans):
    anchors = [label for label in INVOICE_NUMBER_LABEL.finditer(text) if label[0].endswith(":")]
    reason = "invoice_number_is_reference_label"
    for label in REFERENCE_LABEL.finditer(text):
        word = label["word"]
        start, end = label.span("word")
        box = evidence(spans, start, end)
        prefix = label["prefix"]
        if prefix:
            prefix_box = evidence(spans, *label.span("prefix"))
            if 0 <= box[0] - prefix_box[2] <= prefix_box[3] - prefix_box[1]:
                yield compact(prefix), prefix_box, reason
        if (not word.endswith(":") and not prefix
                and any(is_inline_value(text, start, box, anchor, spans) for anchor in anchors)):
            continue
        yield compact(word.rstrip(":")), box, reason


def is_inline_value(text, start, box, label, spans):
    if label.end() >= start or text[label.end():start].strip():
        return False
    anchor = evidence(spans, *label.span())
    return 0 <= box[0] - anchor[2] <= 2 * (anchor[3] - anchor[1])


def competing_number_evidence(tokens, *, include_reference=True):
    result = []
    for text, spans in located_rows(tokens):
        if include_reference:
            result.extend(reference_label_evidence(text, spans))
        for reason, label_pattern, value_pattern in ROLE_PATTERNS:
            for label in label_pattern.finditer(text):
                value = value_pattern.match(text, label.end())
                if value and any(char.isdigit() for char in value[0]):
                    result.append((compact(value[0]), evidence(spans, *value.span()), reason))
                    result.extend((compact(token["text"]), token["image_box"], reason)
                                  for start, end, token in spans if label.start() <= start and end <= label.end())
    return result


def number_role_conflict(value, box, competing):
    if value is None or box is None:
        return None
    key = compact(value)
    return next((reason for text, region, reason in competing if key == text and overlap(box, region)), None)
