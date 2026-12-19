"""Associate Spanish and Portuguese number and competing labels with OCR geometry."""
import re
import unicodedata
from statistics import median

from operia.dataset import SIZE
from operia.header_policy_experiment import DATE_VALUE, ID_VALUE
from operia.number_edge_guard import RIGHT_MARGIN
from operia.number_role_evidence import compact
from operia.public_invoice_benchmark import evidence, located_rows

# Tesseract's English dictionary reads abbreviated number signs in several forms.
NUMBER_WORD = r"(?:n[uod]mero|n\.?\s*[o2@®e](?:[.¢])?)"
NUMBER_LABEL = (
    rf"(?:{NUMBER_WORD}\s+d[ea]\s+(?:factura|fatura|nota\s+fiscal|nf-?e)"
    rf"|(?:factura|fatura|nota\s+fiscal)\s+{NUMBER_WORD}|folio(?=\s*[:;]))"
)
DATE_LABEL = (
    r"(?:fecha\s+(?:de\s+)?(?:emisi[o6ed]n|vencimiento|expedicion)"
    r"|data\s+(?:de\s+)?(?:emiss[ad]o|vencimento))"
)
LOCAL_LABELS = re.compile(
    rf"(?<!\w)(?:(?P<number>{NUMBER_LABEL})|(?P<date>{DATE_LABEL})"
    r"|(?P<order>orden\s+de\s+compra|pedido\s+de\s+compra)"
    r"|(?P<reference>referencia(?:\s+(?:del?\s+cliente|do\s+cliente))?(?=\s*[:;])))"
    r"(?![\w/-])\s*[:;&]?",
)
LOCAL_DATE = re.compile(
    rf"(?:{DATE_VALUE.pattern}|\d{{1,2}}[.-]\d{{1,2}}[.-]\d{{4}}|\d{{4}}/\d{{1,2}}/\d{{1,2}})"
)
REASONS = {
    "date": "invoice_number_is_date",
    "order": "invoice_number_is_purchase_order",
    "reference": "invoice_number_is_reference_label",
}


def fold(text):
    folded = []
    for char in text:
        if char in "°º":
            folded.append("o")
        else:
            folded.append(unicodedata.normalize("NFD", char.lower())[0])
    return "".join(folded)


def localized_rows(tokens):
    result = []
    for text, spans in located_rows(tokens):
        # Keep character offsets identical to those used to recover OCR token boxes.
        labels = [(match, evidence(spans, *match.span())) for match in LOCAL_LABELS.finditer(fold(text))]
        result.append((spans, labels))
    return result


def candidate(token, role):
    value = token["text"]
    if role == "date":
        return value if LOCAL_DATE.fullmatch(value) else None
    if LOCAL_DATE.fullmatch(value) or not ID_VALUE.fullmatch(value) or not any(ch.isdigit() for ch in value):
        return None
    if role == "number":
        if token["confidence"] < 65 or SIZE[0] - token["image_box"][2] <= RIGHT_MARGIN:
            return None
    return value


def horizontal_tokens(spans, labels, match):
    next_label = next((other.start() for other, _ in labels if other.start() > match.start()), spans[-1][1])
    return [token for start, end, token in spans if match.end() <= start and end <= next_label]


def vertical_token(rows, row, anchor, height):
    left, _, _, bottom = anchor
    for spans, labels in rows[row + 1:]:
        if not spans:
            continue
        if min(token["image_box"][1] for _, _, token in spans) - bottom > 3 * height:
            return None
        if any(abs(region[0] - left) <= height for _, region in labels):
            return None
        aligned = [token for _, _, token in spans if abs(token["image_box"][0] - left) <= height
                   and -.15 * height <= token["image_box"][1] - bottom <= 3 * height]
        if aligned:
            return aligned[0] if len(aligned) == 1 else None
    return None


def aligned_value(box, anchor, support, height):
    return any(
        0 < value_box[1] - box[1] <= 8 * height
        and abs(value_box[0] - box[0]) <= 2 * height
        and abs(label_box[0] - anchor[0]) <= 2 * height
        for label_box, value_box in support
    )


def localized_number_evidence(tokens):
    if not tokens:
        return None, []
    rows = localized_rows(tokens)
    height = max(1, median(token["image_box"][3] - token["image_box"][1] for token in tokens))
    competing = []
    support = []
    number_slots = []
    for index, (spans, labels) in enumerate(rows):
        for match, anchor in labels:
            role = match.lastgroup
            same_row = horizontal_tokens(spans, labels, match)
            below = vertical_token(rows, index, anchor, height)
            if role == "number":
                if anchor[1] < .55 * SIZE[1]:
                    number_slots.append((anchor, same_row, below))
                continue
            reason = REASONS[role]
            competing.extend((compact(token["text"]), token["image_box"], reason)
                             for start, end, token in spans if match.start() <= start and end <= match.end())
            region_tokens = same_row[:3] if role == "date" else same_row[:1]
            if below is not None and not region_tokens:
                region_tokens = [below]
            for token in region_tokens:
                value = candidate(token, role)
                box = token["image_box"]
                if value and box[0] - anchor[2] <= 22 * height:
                    competing.append((compact(value), box, reason))
                    if role == "date":
                        support.append((anchor, box))
                    break

    if len(number_slots) != 1:
        return None, competing
    anchor, same_row, below = number_slots[0]
    if same_row:
        token = same_row[0]
        box = token["image_box"]
        gap = box[0] - anchor[2]
        if gap <= 6 * height or aligned_value(box, anchor, support, height):
            value = candidate(token, "number")
            if value:
                return {"value": value, "box": box}, competing
        if gap <= 6 * height:
            return None, competing
    if below is not None:
        value = candidate(below, "number")
        if value:
            return {"value": value, "box": below["image_box"]}, competing
    return None, competing
