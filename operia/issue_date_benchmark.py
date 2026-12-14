"""Trace issue-date errors and evaluate explicit date roles with serving inference."""
import argparse
import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

from operia.invoice_inference import inference
from operia.invoice_io import canonical_box, route
from operia.pilot import overlap
from operia.public_invoice_benchmark import evidence, located_rows, reference_date

ISSUE = {"date of issue", "invoice date", "issue date", "issued on"}
OTHER = {"due date", "payment due", "payment date", "delivery date", "order date"}
LABEL = re.compile(
    r"(?<!\S)(" + "|".join(sorted(ISSUE | OTHER)) + r")\s*:\s*", re.I
)


def date_roles(tokens):
    for text, spans in located_rows(tokens):
        labels = list(LABEL.finditer(text))
        # An unrelated prefix leaves the row outside this explicit-label policy.
        if not labels or labels[0].start():
            continue
        for i, label in enumerate(labels):
            end = labels[i+1].start() if i+1 < len(labels) else len(text)
            raw = text[label.end():end].rstrip(" |;")
            value = reference_date(raw)
            box = evidence(spans, label.end(), label.end()+len(raw)) if value else None
            yield dict(label=label[1].casefold(), raw=raw, value=value, box=box)


def select_issue_date(baseline, roles):
    explicit = [role for role in roles if role["label"] in ISSUE]
    if explicit:
        values = {role["value"] for role in explicit}
        if len(values) == 1 and None not in values:
            return explicit[0]["value"], explicit[0]["box"]
        return None, None
    value, box = baseline
    if any(value is not None and value == role["value"] and role["box"] is not None
           and overlap(box, role["box"]) for role in roles):
        return None, None
    return baseline


def reserved_document(layout, index):
    """New layouts and date pairs, separate from the original failure fixtures."""
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.pdfgen.canvas import Canvas

    year = 2025 + index
    iso = f"{year}-09-23"
    day_first = f"23/09/{year}"
    due = f"{year}-10-04"
    specs = {
        "due_above": [("Payment due:", due, 350, 370), ("Issued on:", day_first, 54, 315)],
        "same_row": [("Issue date:", day_first, 54, 322), ("Due date:", due, 320, 322)],
        "iso_and_delivery": [("Issue date:", iso, 325, 348), ("Delivery date:", due, 54, 270)],
        "ambiguous_issue": [("Issue date:", f"09/10/{year}", 54, 340), ("Payment due:", due, 54, 290)],
        "conflicting_issue": [("Issued on:", iso, 54, 360), ("Issue date:", f"{year}-09-24", 54, 320)],
        "due_only": [("Due date:", due, 325, 330)],
        "unknown_issue_label": [("Tax point:", iso, 54, 310), ("Due date:", due, 325, 260)],
        "existing_date_label": [("Date:", iso, 55, 310), ("Due date:", due, 325, 260)],
    }
    buffer = BytesIO()
    size = (680, 520)
    canvas = Canvas(buffer, pagesize=size, invariant=1)
    canvas.setFont("Helvetica", 18)
    canvas.drawString(54, 458, "PURCHASE INVOICE")
    canvas.drawString(54, 419, "Supplier: Silver Cedar Books")
    for label, value, x, y in specs[layout]:
        canvas.drawString(x, y, f"{label} {value}")
    canvas.drawString(54, 186, "Order details: Printed catalogues")
    canvas.drawString(54, 123, "Quantity: 120")
    canvas.drawString(54, 72, "Amount due: 465.20")
    canvas.drawString(400, 72, "Currency: USD")
    canvas.save()
    if layout in {"ambiguous_issue", "conflicting_issue", "due_only"}:
        return buffer.getvalue(), (None, None)
    label, value, x, y = specs[layout][1 if layout == "due_above" else 0]
    left = x + stringWidth(f"{label} ", "Helvetica", 18)
    ref = [left, size[1]-y-15, left+stringWidth(value, "Helvetica", 18), size[1]-y+5]
    return buffer.getvalue(), (iso, canonical_box(ref, *size))


def evaluate(job):
    cohort, layout, index, mode = job
    if cohort == "original_errors":
        from operia.invoice_layout_benchmark import LAYOUTS, fixture

        pdf, expected = fixture(LAYOUTS[layout], index)
        truth, truth_box = expected["date"]
    else:
        pdf, (truth, truth_box) = reserved_document(layout, index)
    options = dict(mode=mode, inspect_text=mode == "native")
    result = inference(pdf, model="logistic", **options)
    doc = route(pdf, **options)
    expected_engine = "pdf_native" if mode == "native" else "tesseract"
    if result["route"] != expected_engine or doc["engine"] != expected_engine:
        raise RuntimeError(f"{layout}/{mode}: expected {expected_engine}, got {result['route']} ({doc['reason']})")
    field = result["fields"]["date"]
    baseline = field["value"], field["evidence_box"]
    roles = list(date_roles(doc["tokens"]))
    candidates = [c for c in result["candidates"] if c["field"] == "date"]
    proposal_reachable = truth is not None and any(
        c["value"] == truth and overlap(c["box"], truth_box) for c in candidates
    )
    recognized_issue = truth is not None and any(
        role["label"] in ISSUE and role["value"] == truth and overlap(role["box"], truth_box)
        for role in roles if role["box"] is not None
    )
    return dict(cohort=cohort, layout=layout, index=index, route=result["route"],
                truth=truth, truth_box=truth_box, baseline=baseline,
                explicit=select_issue_date(baseline, roles), recognized_issue=recognized_issue,
                proposal_reachable=proposal_reachable, roles=roles, candidates=candidates)


def metrics(records):
    output = Counter()
    for item in records:
        truth = item["truth"]
        output["executions"] += 1
        output["expected"] += truth is not None
        output["corrected"] += truth is not None and item["baseline"][0] != truth == item["explicit"][0]
        output["lost"] += truth is not None and item["baseline"][0] == truth != item["explicit"][0]
        output["recognized_issue"] += item["recognized_issue"]
        output["reachable_issue"] += item["proposal_reachable"]
        for policy in ("baseline", "explicit"):
            value, box = item[policy]
            output[f"{policy}_correct"] += value is not None and value == truth
            output[f"{policy}_wrong"] += value is not None and value != truth
            output[f"{policy}_grounded"] += value is not None and value == truth and overlap(box, item["truth_box"])
            output[f"{policy}_abstained"] += value is None
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", default=4, type=int)
    args = parser.parse_args()
    reserved = ("due_above", "same_row", "iso_and_delivery", "ambiguous_issue",
                "conflicting_issue", "due_only", "unknown_issue_label", "existing_date_label")
    jobs = [("original_errors", name, i, "ocr") for name in ("discount", "retention") for i in range(4)]
    jobs += [("reserved", name, i, mode) for name in reserved for i in range(2) for mode in ("native", "ocr")]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        values = list(pool.map(evaluate, jobs))
    output = dict(tesseract=subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0],
                  model="logistic", summaries={
                      cohort: metrics([item for item in values if item["cohort"] == cohort])
                      for cohort in ("original_errors", "reserved")
                  }, cases=values)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
