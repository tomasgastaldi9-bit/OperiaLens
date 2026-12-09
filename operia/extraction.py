"""Extract labeled fields and retain candidate decisions for auditing."""
import json
import re
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from statistics import mean

from operia.dataset import ALTERNATIVE, FIELDS, LABELS, write_json
from operia.ocr import distance

ALIASES = {label.casefold(): field for mapping in (LABELS, ALTERNATIVE) for field, label in mapping.items()}
ALIASES["payment copy"] = "total"
AMOUNT = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+\.\d{2}|\d{1,3}(?:\.\d{3})+,\d{2}|\d+[.,]\d{2})(?![\d.,])")
LABEL = re.compile(r"^\s*([A-Za-z][A-Za-z ]+?)\s*[:;]\s*(.*)$")


def normalize(field, text):
    text = text.strip()
    if field in FIELDS[4:]:
        if not AMOUNT.fullmatch(text):
            return None
        separator = text[-3]
        canonical = text.replace("," if separator == "." else ".", "").replace(",", ".")
        return f"{Decimal(canonical):.2f}"
    if field == "date":
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            try:
                return date.fromisoformat(text).isoformat()
            except ValueError:
                return None
        return None
    if field == "invoice_number":
        return text if re.fullmatch(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*", text) else None
    if field == "currency":
        return text if text in {"USD", "EUR"} else None
    return text if re.fullmatch(r"[A-Za-z][A-Za-z &.'-]*", text) else None


def match_label(raw):
    if raw in ALIASES:
        return ALIASES[raw], 0
    matches = [label for label in ALIASES if len(label) >= 6 and distance(raw, label) == 1]
    if len(matches) == 1:
        return ALIASES[matches[0]], 1
    return None, None


def spatial_lines(tokens):
    groups = []
    for token in sorted(tokens, key=lambda t: (t["box"][1]+t["box"][3])/2):
        center = (token["box"][1]+token["box"][3])/2
        if not groups or center - groups[-1][0] > 12:
            groups.append((center, []))
        groups[-1][1].append(token)
    return [sorted(group, key=lambda t: t["box"][0]) for _, group in groups]


def extract(text, tokens=None):
    candidates = []
    groups = spatial_lines(tokens) if tokens is not None else [None] * len(text.splitlines())
    lines = [" ".join(t["text"] for t in group) for group in groups] if tokens is not None else text.splitlines()
    for line, group in zip(lines, groups):
        match = LABEL.fullmatch(line)
        if not match:
            candidates.append(dict(field=None, line=line, rejection="missing_label"))
            continue
        raw, content = match.groups()
        field, edits = match_label(raw.casefold())
        if not field:
            candidates.append(dict(field=None, line=line, label=raw, rejection="unknown_or_tied_label"))
            continue
        fragments = AMOUNT.findall(content) if field in FIELDS[4:] else [content]
        if not fragments:
            fragments = [content]
        for fragment in fragments:
            value_tokens = []
            if group:
                after = " ".join(t["text"] for t in group).find(":")
                end = 0
                for token in group:
                    end += len(token["text"]) + 1
                    if end - 1 > after + 1:
                        value_tokens.append(token)
                if len(fragments) > 1:
                    value_tokens = [t for t in value_tokens if fragment in t["text"]]
            boxes = [t["box"] for t in value_tokens]
            box = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                   max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None
            value = normalize(field, fragment)
            candidates.append(dict(field=field, label=raw, label_edits=edits, line=line,
                                   raw=fragment, value=value, box=box,
                                   confidence=mean(t["confidence"] for t in value_tokens) if boxes else None,
                                   x_gap=box[0]-group[0]["box"][2] if box else None,
                                   rejection=None if value is not None else "invalid_value"))
    values = dict.fromkeys(FIELDS)
    for field in FIELDS:
        valid = [c for c in candidates if c["field"] == field and c["rejection"] is None]
        if not valid:
            continue
        best = min(c["label_edits"] for c in valid)
        preferred = [c for c in valid if c["label_edits"] == best]
        unique = {c["value"] for c in preferred}
        for c in valid:
            if c["label_edits"] != best:
                c["rejection"] = "less_exact_label"
            elif len(unique) > 1:
                c["rejection"] = "ambiguous_values"
        if len(unique) == 1:
            values[field] = preferred[0]["value"]
    amounts = [values[f] for f in FIELDS[4:]]
    arithmetic = None if None in amounts else Decimal(amounts[0]) + Decimal(amounts[1]) == Decimal(amounts[2])
    return dict(values=values, candidates=candidates, arithmetic_valid=arithmetic)


def scores(rows):
    actual = [(r["truth"][f], r["values"][f]) for r in rows for f in FIELDS]
    tp = sum(a == b and a is not None for a, b in actual)
    predicted = sum(b is not None for _, b in actual)
    expected = sum(a is not None for a, _ in actual)
    return dict(precision=tp/max(1, predicted), recall=tp/max(1, expected),
                f1=2*tp/max(1, predicted+expected), coverage=predicted/len(actual),
                abstentions=len(actual)-predicted,
                field_accuracy={f: mean(r["truth"][f] == r["values"][f] for r in rows) for f in FIELDS},
                exact_invoices=sum(r["truth"] == r["values"] for r in rows), invoices=len(rows))


def benchmark():
    records = json.loads(Path("data/baseline/manifest.json").read_text())
    ocr = {r["id"]: r for r in json.loads(Path("reports/ocr_runs.json").read_text()) if r["method"] == "original"}
    groups = defaultdict(list)
    for r in records:
        result = ocr[r["id"]]
        for name, text, tokens in (
            ("reference_text", r["reference"], None), ("reference_spatial", r["reference"], r["tokens"]),
            ("ocr_text", result["text"], None), ("ocr_spatial", result["text"], result["tokens"]),
        ):
            groups[name].append(dict(id=r["id"], truth=r["values"], **extract(text, tokens)))
    summary = {name: scores(rows) for name, rows in groups.items()}
    write_json(Path("reports/extraction.json"), summary)
    write_json(Path("reports/extraction_runs.json"), groups)
    return summary
