"""Stress-test abstention recovery against the full serving extractor."""
import argparse
import hashlib
import json
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from io import BytesIO
from pathlib import Path

from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

from operia.invoice_inference import inference
from operia.invoice_io import canonical_box, route
from operia.pilot import overlap
from operia.public_invoice_benchmark import amount_evidence, header_evidence

TARGETS = ("invoice_number", "date", "subtotal", "tax", "total")
SIZE = (720, 540)
ENGINE_BASE = "42ac50aa96fe914daac4e594254d34c8ba3dc5f6"


@dataclass(frozen=True)
class Layout:
    number: str = "Invoice no:"
    date: str = "Date of issue:"
    date_format: str = "day_first"
    columns: tuple = ("subtotal", "tax", "total")
    adjustment: str = ""
    two_columns: bool = False


LAYOUTS = {
    "split_header": Layout(two_columns=True),
    "iso_and_due_date": Layout("Invoice number:", "Invoice date:", "iso"),
    "ambiguous_date": Layout(date_format="ambiguous"),
    "unsupported_labels": Layout("Bill identifier:", "Billed on:", two_columns=True),
    "tax_before_subtotal": Layout(columns=("tax", "subtotal", "total")),
    "total_first": Layout(columns=("total", "subtotal", "tax"), two_columns=True),
    "discount": Layout(adjustment="discount"),
    "retention": Layout(adjustment="retention", two_columns=True),
}


def fixture(layout, index):
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=SIZE, invariant=1)
    canvas.setFont("Helvetica", 16)
    expected = {}

    def draw(text, x, y, field=None, value=None):
        canvas.drawString(x, y, text)
        if field:
            box = [x, SIZE[1]-y-13, x+stringWidth(text, "Helvetica", 16), SIZE[1]-y+4]
            expected[field] = (value, canonical_box(box, *SIZE))

    def labeled(label, text, x, y, field, value):
        draw(label, x, y)
        draw(text, x + stringWidth(label + " ", "Helvetica", 16), y, field, value)

    draw("PURCHASE INVOICE", 60, 481)
    draw("White Birch Components", 60, 448)
    invoice_no = f"00-{1634 + 31 * index}"
    labeled(layout.number, invoice_no, 60, 385, "invoice_number", invoice_no)
    dates = {
        "iso": ("2026-04-17", "2026-04-17"),
        "day_first": ("17/04/2026", "2026-04-17"),
        "ambiguous": ("07/04/2026", None),
    }
    printed_date, iso = dates[layout.date_format]
    labeled(layout.date, printed_date, 355 if layout.two_columns else 60, 346, "date", iso)
    draw("Due date: 2026-05-17", 60, 305)
    draw("Description", 62, 252)
    draw("Replacement assembly", 62, 219)

    net = Decimal(1400 + 137 * index) / 10
    tax = Decimal(145 + 11 * index) / 10
    adjustment = Decimal("12.25") if layout.adjustment else Decimal(0)
    total = net + tax - adjustment
    values = {"subtotal": net, "tax": tax, "total": total}
    if layout.adjustment:
        draw(f"{layout.adjustment.title()}: {adjustment:.2f}", 62, 178)
    names = {"subtotal": "Net before adjustment", "tax": "Sales tax", "total": "Amount due"}
    draw("Total", 61, 90)
    for x, field in zip((160, 345, 530), layout.columns, strict=True):
        draw(names[field], x, 126)
        value = f"{values[field]:.2f}"
        draw("$ " + value.replace(".", ","), x, 90, field, value)
    canvas.save()
    return buffer.getvalue(), expected


def compare(example):
    name, layout, index, mode = example
    pdf, expected = fixture(layout, index)
    options = dict(mode=mode, inspect_text=mode == "native")
    result = inference(pdf, model="logistic", **options)
    routed = route(pdf, **options)
    expected_engine = "pdf_native" if mode == "native" else "tesseract"
    if result["route"] != expected_engine or result["route"] != routed["engine"]:
        raise RuntimeError(f"Unexpected engine for {name}/{mode}")
    tokens = routed["tokens"]
    recovery = header_evidence(tokens) | amount_evidence(tokens)
    output = {}
    for field, (truth, box) in expected.items():
        original = result["fields"][field]
        candidate = recovery.get(field) if original["value"] is None else None
        output[field] = dict(expected=truth, expected_box=box,
                             baseline=[original["value"], original["evidence_box"]],
                             recovery=list(candidate) if candidate else None)
    return dict(layout=name, index=index, route=expected_engine,
                sha256=hashlib.sha256(pdf).hexdigest(), fields=output)


def score(documents):
    totals = {field: Counter() for field in TARGETS}
    for document in documents:
        for field, item in document["fields"].items():
            truth, box = item["expected"], item["expected_box"]
            baseline = item["baseline"]
            recovery = item["recovery"]
            counts = totals[field]
            counts["expected"] += truth is not None
            for method, (value, evidence) in (("baseline", baseline), ("with_fallback", recovery or baseline)):
                correct = value is not None and value == truth
                counts[f"{method}_correct"] += correct
                counts[f"{method}_wrong"] += value is not None and not correct
                counts[f"{method}_grounded"] += correct and overlap(evidence, box)
            counts["added"] += recovery is not None
    return totals


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    examples = [(name, layout, index, mode) for name, layout in LAYOUTS.items()
                for index in range(4) for mode in ("native", "ocr")]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(compare, examples))
    report = dict(engine_base=ENGINE_BASE, model="logistic",
                  tesseract=subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0],
                  documents=len(examples) // 2, executions=len(results), overall=score(results),
                  by_layout={name: score([r for r in results if r["layout"] == name]) for name in LAYOUTS},
                  by_engine={name: score([r for r in results if r["route"] == name])
                             for name in ("pdf_native", "tesseract")}, predictions=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
