"""Evaluate the production rules on a pinned public invoice-image sample."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from importlib.metadata import version

from operia.audit_candidates import candidates, union
from operia.audit_ocr import rows
from operia.dataset import FIELDS
from operia.extraction import normalize
from operia.inference_features import rule_choices
from operia.invoice_io import DocumentError, route
from operia.logistic_metrics import prf

REVISION = "d2cde298e79c94fb05bc320999deb4b7889b0464"
DATASET_URL = "https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1"
SOURCES = {
    "validation": ("b8a5c4a6237baf25", "dcc1d76abc7a779c0a6724359ccabd4e384162a7d6ef3d73ed473b4eb4ee76b4"),
    "test": ("56af6bd5ff7eb34d", "712a9a65000d6a2cf04d41bc794843ca30452bb87473951b1adafd3610eab08b"),
}
AMOUNT_KEYS = ("total_net_worth", "total_vat", "total_gross_worth")
MONEY = r"\$?\s*(?:[0-9]{1,3}(?: [0-9]{3})+|[0-9]+),[0-9]{2}"
TOTAL_ROW = re.compile(rf"Total\s+({MONEY})\s+({MONEY})\s+({MONEY})", re.I)
HEADER_LABELS = {
    "invoice no": "invoice_number",
    "invoice no.": "invoice_number",
    "invoice number": "invoice_number",
    "date of issue": "date",
    "invoice date": "date",
}
METHODS = ("rules", "row", "row_and_header")


def money(text):
    text = " ".join(text.split())
    if re.fullmatch(MONEY, text):
        return text.replace("$", "").replace(" ", "").replace(",", ".")
    return None


def reference_date(value):
    iso = normalize("date", value)
    if iso is not None:
        return iso
    # Only independently unambiguous dates are scored.
    interpretations = set()
    for pattern in ("%m/%d/%Y", "%d/%m/%Y"):
        try:
            interpretations.add(datetime.strptime(value, pattern).date().isoformat())
        except ValueError:
            continue
    return interpretations.pop() if len(interpretations) == 1 else None


def references(parsed):
    header = parsed.get("header")
    summary = parsed.get("summary")
    if not isinstance(header, dict) or not isinstance(summary, dict):
        return None
    output = dict.fromkeys(FIELDS)
    output["invoice_number"] = normalize("invoice_number", header.get("invoice_no") or "")
    output["date"] = reference_date(header.get("invoice_date") or "")
    # Seller labels include street addresses. A dollar sign alone does not specify ISO currency.
    output.update(zip(FIELDS[4:], (money(summary.get(key) or "") for key in AMOUNT_KEYS), strict=True))
    return output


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


def amount_evidence(tokens):
    hypotheses = {}
    for line, spans in located_rows(tokens):
        match = TOTAL_ROW.fullmatch(line)
        if match:
            values = tuple(money(value) for value in match.groups())
            net, tax, gross = map(Decimal, values)
            if net + tax == gross:
                boxes = [evidence(spans, *match.span(i)) for i in range(1, 4)]
                hypotheses.setdefault(values, boxes)
    if len(hypotheses) != 1:
        return {}
    values, boxes = next(iter(hypotheses.items()))
    return dict(zip(FIELDS[4:], zip(values, boxes, strict=True), strict=True))


def reconciled_amounts(tokens):
    matches = amount_evidence(tokens)
    return tuple(matches[field][0] for field in FIELDS[4:]) if matches else None


def header_evidence(tokens):
    """Recover unambiguous values from explicitly labeled, single-value rows."""
    proposals = {field: {} for field in ("invoice_number", "date")}
    for text, spans in located_rows(tokens):
        label, _, raw = text.partition(":")
        field = HEADER_LABELS.get(label.strip().casefold())
        if field is None:
            continue
        raw = raw.strip()
        if field == "date":
            value = reference_date(raw)
        else:
            value = normalize(field, raw) if re.search(r"[0-9]", raw) else None
        box = evidence(spans, len(text) - len(raw), len(text)) if value is not None else None
        proposals[field].setdefault(value, box)
    return {
        field: next(iter(values.items()))
        for field, values in proposals.items()
        if len(values) == 1 and None not in values
    }


def header_values(tokens):
    return {field: value for field, (value, _) in header_evidence(tokens).items()}


def load_source(folder, split):
    suffix, expected = SOURCES[split]
    source = folder / f"{split}.parquet"
    if not source.exists():
        url = f"{DATASET_URL}/resolve/{REVISION}/data/{split}-00000-of-00001-{suffix}.parquet"
        with urlopen(url, timeout=60) as response, TemporaryDirectory(dir=folder) as temporary:
            data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected dataset bytes for {split}")
            download = Path(temporary) / source.name
            download.write_bytes(data)
            download.replace(source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected dataset bytes for {split}")
    import duckdb

    with duckdb.connect() as database:
        return database.execute("SELECT image.bytes, ground_truth FROM read_parquet(?)", [str(source)]).fetchall()


def prepare(folder):
    examples = []
    excluded = Counter()
    supplier_splits = {}
    image_splits = {}
    seller_splits = {}
    # Inspect only reference structure and overlap keys here; no predictions inform the split.
    for split in SOURCES:
        for index, (image, truth) in enumerate(load_source(folder, split)):
            parsed = json.loads(truth)["gt_parse"]
            expected = references(parsed)
            if expected is None:
                excluded[split] += 1
                continue
            header = parsed["header"]
            supplier = re.sub(r"[^a-z0-9]", "", (header.get("seller_tax_id") or "").casefold())
            seller = re.sub(r"[^a-z0-9]", "", (header.get("seller") or "").casefold())
            if not (supplier or seller):
                excluded[split] += 1
                continue
            digest = hashlib.sha256(image).hexdigest()
            for key, seen in ((supplier, supplier_splits), (seller, seller_splits), (digest, image_splits)):
                if key and seen.setdefault(key, split) != split:
                    raise ValueError(f"Cross-split overlap in {split}:{index}")
            examples.append((split, index, image, expected))
    return examples, dict(excluded), len(supplier_splits)


def evaluate(example):
    split, index, image, expected = example
    try:
        tokens = route(image)["tokens"]
    except DocumentError:
        return [
            dict(split=split, invoice=index, field=field, expected=expected[field],
                 rules=None, row=None, row_and_header=None, rule_diagnostic="document_error")
            for field in FIELDS
        ]
    proposed = candidates(tokens)
    ranking = rule_choices({
        "metadata": [{"image_id": "invoice", **candidate} for candidate in proposed],
        "raw": [candidate["features"] for candidate in proposed],
    })
    baseline = {field: selection[2] for (_, field), selection in ranking.items()}
    trial = dict(baseline)
    amounts = reconciled_amounts(tokens)
    if amounts is not None:
        trial.update(zip(FIELDS[4:], amounts, strict=True))
    header_trial = dict(trial)
    for field, value in header_values(tokens).items():
        header_trial.setdefault(field, value)
    output = []
    for field, truth in expected.items():
        value = baseline.get(field)
        if truth is None:
            reason = "unscored"
        elif value == truth:
            reason = "correct"
        else:
            matches = [c for c in proposed if c["field"] == field and c["value"] == truth]
            if not matches:
                reason = "no_exact_candidate"
            elif any(c["rule_rejection"] is None for c in matches):
                reason = "selection"
            else:
                reason = "rule_filtering"
        output.append(dict(split=split, invoice=index, field=field, expected=truth,
                           rules=value, row=trial.get(field), row_and_header=header_trial.get(field),
                           rule_diagnostic=reason))
    return output


def metrics(records, method):
    scorable = [r for r in records if r["expected"] is not None]
    matches = sum(r["expected"] == r[method] for r in scorable)
    predicted = sum(r[method] is not None for r in scorable)
    return dict(scorable=len(scorable), predicted=predicted, correct=matches,
                coverage=predicted / len(scorable) if scorable else None,
                **prf(matches, predicted, len(scorable)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("private/public-invoices"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    examples, excluded, suppliers = prepare(args.directory)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = [record for page in pool.map(evaluate, examples) for record in page]
    with (args.directory / "values.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    report = dict(dataset_revision=REVISION, parquet_sha256={s: pair[1] for s, pair in SOURCES.items()},
                  engine_base="42ac50aa96fe914daac4e594254d34c8ba3dc5f6",
                  python=sys.version.split()[0], duckdb=version("duckdb"),
                  tesseract=subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0],
                  distinct_supplier_tax_ids=suppliers, excluded=excluded, splits={})
    for split in SOURCES:
        records = [r for r in results if r["split"] == split]
        report["splits"][split] = {
            "documents": len(records) // len(FIELDS),
            "rule_diagnostics": dict(Counter(r["rule_diagnostic"] for r in records)),
            **{method: {"micro": metrics(records, method), "fields": {
                field: metrics([r for r in records if r["field"] == field], method) for field in FIELDS
            }} for method in METHODS},
        }
    (args.directory / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
