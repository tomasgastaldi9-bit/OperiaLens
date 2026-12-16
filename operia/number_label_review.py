"""Review reasons for a recognized invoice-number label without a selected value."""
from operia.dataset import SIZE
from operia.number_column_locator import LABEL, PO
from operia.number_edge_guard import near_truncated_edge, right_edge_features
from operia.public_invoice_benchmark import evidence, located_rows

LABEL_FOUND = "invoice_number_label_found"
CHECK_EDGE = "invoice_number_check_right_edge"


def number_label_reason(tokens, raster):
    matches = [(line, spans, label) for line, spans in located_rows(tokens) for label in LABEL.finditer(line)]
    if len(matches) != 1:
        return None
    line, spans, label = matches[0]
    label_tokens = [token for start, end, token in spans if start < label.end() and label.start() < end]
    if PO.search(line) or any(token["confidence"] < 65 for token in label_tokens):
        return None
    label_box = evidence(spans, *label.span())
    if SIZE[0] - label_box[2] <= 5:
        return CHECK_EDGE
    following = [token for start, _, token in spans
                 if start >= label.end() and any(char.isdigit() for char in token["text"])]
    if following and near_truncated_edge(right_edge_features(raster, following[-1]["image_box"]), 5, .05):
        return CHECK_EDGE
    return LABEL_FOUND
