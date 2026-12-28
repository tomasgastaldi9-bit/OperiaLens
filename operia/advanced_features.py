"""Derive association and arithmetic features solely from frozen inference inputs."""
import gzip
import itertools
import json
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from decimal import Decimal
from statistics import median

import numpy as np

from operia.audit_candidates import center, label_relation, label_spans
from operia.audit_ocr import rows
from operia.dataset import FIELDS, SIZE

MONEY = ("subtotal", "tax", "total")

GEOMETRY = (
    "anchor_cost", "anchor_dx", "anchor_dy", "horizontal_overlap", "vertical_overlap",
    "row_offset", "column_offset", "competing_cost", "own_minus_other", "own_nearer",
    "relative_rank", "gap_to_best", "gap_to_other_candidate", "confidence_rank", "neighbor_count",
)
CONTEXT = ("near_currency", "money_neighbors", "money_same_column", "money_value_repeats",
           "money_signed_log", "money_zero")
ARITHMETIC = ("arithmetic_exact", "arithmetic_residual", "arithmetic_supported", "arithmetic_exact_count")
INTERACTION = ("anchor_cost", "row_offset", "column_offset", "own_minus_other", "relative_rank",
               "gap_to_best", "vertical_overlap", "horizontal_overlap")
GROUPS = {
    "geometry": GEOMETRY,
    "context": CONTEXT,
    "arithmetic": ARITHMETIC,
    "interactions": tuple(f"{field}:{name}" for field in FIELDS for name in INTERACTION),
}
COLUMNS = (*GEOMETRY, *CONTEXT, *ARITHMETIC, *GROUPS["interactions"])


def overlap_ratio(a0, a1, b0, b1):
    return max(0, min(a1, b1)-max(a0, b0))/max(1, min(a1-a0, b1-b0))


def anchor_geometry(anchor, box, height):
    relation = label_relation(anchor, box, height)
    ax, ay, bx, by = anchor["box"]
    x, y, xx, yy = box
    # Allow either a right-side value on the same row or an aligned value below.
    right_cost = abs(relation["dy"])*3 + abs(relation["right_gap"])*.15 + 2*max(0, -relation["right_gap"])
    below_cost = abs(relation["left_offset"])*1.5 + abs(relation["below_gap"])*.45 + 2*max(0, -relation["below_gap"])
    return dict(anchor_cost=min(right_cost, below_cost)+.25*anchor["edits"], anchor_dx=relation["dx"],
                anchor_dy=relation["dy"], horizontal_overlap=overlap_ratio(x, xx, ax, bx),
                vertical_overlap=overlap_ratio(y, yy, ay, by), row_offset=abs(relation["dy"]),
                column_offset=min(abs(x-ax), abs(xx-bx))/height)


def money_positions(candidates, local):
    result = {}
    for field in MONEY:
        distinct = {}
        for i, c in enumerate(candidates):
            if c["field"] != field:
                continue
            key = tuple(c["corrected_box"]), Decimal(c["value"])
            cost = local[i]["anchor_cost"]
            if key not in distinct:
                distinct[key] = math.inf if cost is None else cost
        # Fixed inference-only bound. An absent anchor still allows observed candidates.
        result[field] = sorted(distinct, key=lambda k: (distinct[k], k[0], k[1]))[:4]
    return result


def arithmetic_features(field, box, value, pools):
    others = [name for name in MONEY if name != field]
    errors = []
    for first, second in itertools.product(*(pools[name] for name in others)):
        if len({box, first[0], second[0]}) != 3:
            continue
        values = {field: value, others[0]: first[1], others[1]: second[1]}
        errors.append(abs(values["subtotal"] + values["tax"] - values["total"]))
    if not errors:
        return dict.fromkeys(ARITHMETIC)
    return dict(arithmetic_exact=float(min(errors) == 0),
                arithmetic_residual=math.log1p(float(min(errors))),
                arithmetic_supported=len(errors), arithmetic_exact_count=sum(error == 0 for error in errors))


def derive(tokens, candidates):
    """The caller supplies OCR tokens and candidate fields, values and boxes only."""
    height = max(1, median([t["box"][3]-t["box"][1] for t in tokens])) if tokens else 1
    anchors = list(label_spans(rows(tokens)))
    by_field = defaultdict(list)
    local = []
    unique_money = {}
    currencies = []
    for t in tokens:
        text = t["text"].upper()
        if text in {"USD", "EUR"} or any(s in text for s in "$€"):
            currencies.append(center(t["box"]))
    for i, c in enumerate(candidates):
        field, box = c["field"], c["corrected_box"]
        by_field[field].append(i)
        own, other = [], []
        for a in anchors:
            (own if a["field"] == field else other).append(anchor_geometry(a, box, height))
        best = min(own, key=lambda item: item["anchor_cost"]) if own else dict.fromkeys(GEOMETRY[:7])
        competitor = min((g["anchor_cost"] for g in other), default=None)
        cost = best["anchor_cost"]
        delta = cost-competitor if cost is not None and competitor is not None else None
        local.append({**best, "competing_cost": competitor, "own_minus_other": delta,
                      "own_nearer": None if delta is None else float(delta < 0)})
        if field in MONEY:
            unique_money[tuple(box)] = Decimal(c["value"])
    pools = money_positions(candidates, local)
    field_stats = {}
    for field, indices in by_field.items():
        costs = []
        best_by_value = {}
        for i in indices:
            cost = local[i]["anchor_cost"]
            if cost is not None:
                costs.append(cost)
                value = candidates[i]["value"]
                best_by_value[value] = min(cost, best_by_value.get(value, math.inf))
        # The two cheapest distinct values suffice to find the best competing value.
        alternatives = sorted(best_by_value, key=best_by_value.get)[:2]
        field_stats[field] = (
            sorted(costs),
            [(value, best_by_value[value]) for value in alternatives],
            sorted(candidates[i]["confidence"] for i in indices),
            sorted(center(candidates[i]["corrected_box"])[1] for i in indices),
        )
    for i, c in enumerate(candidates):
        field, box = c["field"], c["corrected_box"]
        key = tuple(box)
        x, y = center(box)
        costs, alternatives, confidences, rows_y = field_stats[field]
        other_cost = next((cost for value, cost in alternatives if value != c["value"]), None)
        radius = 1.5 * height
        m = local[i]
        cost = m["anchor_cost"]
        m.update(
            relative_rank=None if cost is None else bisect_left(costs, cost)/max(1, len(costs)-1),
            gap_to_best=None if cost is None else cost-costs[0],
            gap_to_other_candidate=None if cost is None or other_cost is None else cost-other_cost,
            confidence_rank=(len(confidences)-bisect_right(confidences, c["confidence"]))/max(1, len(confidences)-1),
            neighbor_count=bisect_left(rows_y, y+radius)-bisect_right(rows_y, y-radius)-1,
        )
        if field in MONEY:
            value = Decimal(c["value"])
            m.update(near_currency=min((abs(a-x)/SIZE[0]+abs(b-y)/SIZE[1] for a,b in currencies), default=None),
                     money_neighbors=sum(abs(center(b)[1]-y) < 3*height for b in unique_money if b != key),
                     money_same_column=sum(abs(b[2]-box[2]) < 1.5*height for b in unique_money if b != key),
                     money_value_repeats=sum(v == value for b, v in unique_money.items() if b != key),
                     money_signed_log=math.copysign(math.log1p(float(abs(value))), float(value)),
                     money_zero=float(value == 0))
            m.update(arithmetic_features(field, key, value, pools))
        else:
            m.update(dict.fromkeys((*CONTEXT, *ARITHMETIC)))
        for f in FIELDS:
            for name in INTERACTION:
                m[f"{f}:{name}"] = m[name] if f == field else 0.
        yield m


def load_advanced(tables):
    from operia.ranking_audit import frozen

    source = json.loads(gzip.decompress(frozen("reports/session41/pilot_v2_pages.json.gz")))
    output = defaultdict(list)
    for page in source:
        split = page["split"]
        if split not in ("train", "validation"):
            raise ValueError("Only training and diagnostic validation are allowed")
        proposals = [dict(field=c["field"], value=c["value"], corrected_box=c["corrected_box"],
                          confidence=c["features"]["mean_confidence"]) for c in page["candidates"]]
        for index, (proposal, features) in enumerate(zip(proposals, derive(page["ocr"]["tokens"], proposals), strict=True)):
            metadata = tables[split]["metadata"][len(output[split])]
            if (metadata["image_id"], metadata["candidate_index"], metadata["field"], metadata["value"]) != (
                    page["id"], index, proposal["field"], proposal["value"]):
                raise ValueError("Frozen candidate order changed")
            output[split].append([np.nan if features[key] is None else features[key] for key in COLUMNS])
    assert all(len(output[s]) == len(tables[s]["y"]) for s in tables)
    return {split: np.asarray(data, dtype=float) for split, data in output.items()}


def fit_numeric(data):
    medians = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0 for col in data.T])
    filled = np.where(np.isfinite(data), data, medians)
    means, scales = filled.mean(0), filled.std(0)
    scales[scales == 0] = 1
    return medians, means, scales


def transform_numeric(data, fitted):
    medians, means, scales = fitted
    missing = ~np.isfinite(data)
    return np.column_stack(((np.where(missing, medians, data)-means)/scales, missing))
