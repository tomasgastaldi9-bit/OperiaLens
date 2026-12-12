"""Conservative header policy under evaluation, independent of training labels."""
import re
from datetime import datetime
from statistics import median

from operia.dataset import SIZE
from operia.extraction import normalize
from operia.issue_date_benchmark import ISSUE, OTHER, select_issue_date
from operia.public_invoice_benchmark import evidence, located_rows, reference_date

NUMBER = re.compile(r"(?<!\w)invoice\s+(?:number\b|id\b|no\.?\b\.?|#)(?=\s|:|[0-9])\s*:?\s*", re.I)
ID_VALUE = re.compile(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*(?![\w/-])")
DATE_LABEL = re.compile(
    r"(?<!\w)(" + "|".join(sorted(ISSUE | OTHER | {"date"}, key=lambda label: (-len(label), label)))
    + r")(?!\w)\s*:?\s*", re.I
)
NAMED_DATE = r"\d{1,2}\s*-\s*[A-Za-z]{3}\s*-\s*\d{4}"
DATE_VALUE = re.compile(rf"(?:{NAMED_DATE}|\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{4}})(?![\w/-])")


def normalize_issue_value(raw):
    if re.fullmatch(NAMED_DATE, raw):
        try:
            return datetime.strptime(re.sub(r"\s+", "", raw), "%d-%b-%Y").date().isoformat()
        except ValueError:
            return None
    return reference_date(raw)


def nearby(spans, label, value, height):
    label_box = evidence(spans, label.start(), label.end())
    value_box = evidence(spans, *value.span())
    gap = value_box[0] - label_box[2]
    # Partially shared tokens, such as "#123", naturally have overlapping boxes.
    if gap <= 6 * height:
        return value_box
    return None


def unique(entries):
    values = {value for value, _ in entries}
    return entries[0] if len(values) == 1 and None not in values else (None, None)


def adjacent_to_number(box, anchors, height):
    return box[1] <= .35 * SIZE[1] and any(
        abs(box[1] - anchor[1]) <= 4 * height
        and abs(box[0] - anchor[0]) <= 16 * height
        for anchor in anchors
    )


def supplemental_headers(tokens, baseline):
    if not tokens:
        return dict(baseline)
    height = max(1, median(t["box"][3]-t["box"][1] for t in tokens))
    layout = list(located_rows(tokens))
    numbers = []
    number_anchors = []
    for text, spans in layout:
        for label in NUMBER.finditer(text):
            value = ID_VALUE.match(text, label.end())
            if value is None or not any(ch.isdigit() for ch in value[0]):
                continue
            tail = text[value.end():].lstrip(" ;|")
            if tail and not (DATE_LABEL.match(tail) or NUMBER.match(tail)):
                continue
            box = nearby(spans, label, value, height)
            if box is not None:
                numbers.append((normalize("invoice_number", value[0]), box))
                number_anchors.append(evidence(spans, label.start(), label.end()))
    roles = []
    generic = []
    for text, spans in layout:
        for label in DATE_LABEL.finditer(text):
            value = DATE_VALUE.match(text, label.end())
            box = nearby(spans, label, value, height) if value is not None else None
            role = label[1].casefold()
            normal = normalize_issue_value(value[0]) if box is not None else None
            if role == "date":
                label_box = evidence(spans, label.start(), label.end())
                if label.start() == 0 and adjacent_to_number(label_box, number_anchors, height):
                    generic.append((normal, box))
            else:
                roles.append(dict(label=role, value=normal, box=box))

    number = baseline["invoice_number"] if baseline["invoice_number"][0] else unique(numbers)
    issue = select_issue_date(baseline["date"], roles)
    if issue[0] is None and not any(r["label"] in ISSUE for r in roles):
        issue = unique(generic)
    return dict(invoice_number=number, date=issue)
