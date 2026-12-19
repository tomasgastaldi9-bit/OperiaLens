"""Recognize numbers that OCR locates after a date or purchase-order label."""
import re

from operia.header_policy_experiment import DATE_LABEL, DATE_VALUE, ID_VALUE
from operia.pilot import overlap
from operia.public_invoice_benchmark import evidence, located_rows

PO_LABEL = re.compile(
    # Serif P.O. was read as RO. by Tesseract. Accept that form only with a following value.
    r"(?<!\w)(?:purchase\s+order|p\.?\s*o\.?|ro\.)(?=$|\s|[:#])"
    r"(?:\s+(?:number\b|id\b|no\b\.?))?\s*[:#]?\s*",
    re.IGNORECASE,
)
ROLE_PATTERNS = (
    ("invoice_number_is_date", DATE_LABEL, DATE_VALUE),
    ("invoice_number_is_purchase_order", PO_LABEL, ID_VALUE),
)


def compact(value):
    return "".join(value.split()).casefold()


def competing_number_evidence(tokens):
    result = []
    for text, spans in located_rows(tokens):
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
