"""OCR row coordinates and number-role patterns shared by the Brazilian pilot."""
import re

from operia.audit_candidates import union
from operia.audit_ocr import rows

RIGHT_MARGIN = 10
ISSUE = {"date of issue", "invoice date", "issue date", "issued on"}
OTHER = {"due date", "payment due", "payment date", "delivery date", "order date"}
INVOICE_NUMBER_LABEL = re.compile(r"(?<!\w)invoice\s+(?:number\b|id\b|no\b\.?|#)(?:\s*:)?(?=\s|$)", re.I)
ID_VALUE = re.compile(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*(?![\w/-])")
DATE_LABEL = re.compile(
    r"(?<!\w)(" + "|".join(sorted(ISSUE | OTHER | {"date"}, key=lambda label: (-len(label), label)))
    + r")(?!\w)\s*:?\s*", re.I
)
NAMED_DATE = r"\d{1,2}\s*-\s*[A-Za-z]{3}\s*-\s*\d{4}"
DATE_VALUE = re.compile(rf"(?:{NAMED_DATE}|\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{4}})(?![\w/-])")


def located_rows(tokens):
    for group in rows(tokens):
        pieces = [" ".join(t["text"].split()) for t in group]
        start = 0
        spans = []
        for token, piece in zip(group, pieces, strict=True):
            spans.append((start, start + len(piece), token))
            start += len(piece) + 1
        yield " ".join(pieces), spans


def evidence(spans, start, end):
    return union([token for left, right, token in spans if left < end and start < right], "image_box")
