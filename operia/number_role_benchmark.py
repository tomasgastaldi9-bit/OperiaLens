"""Test labels that compete with invoice numbers in unseen synthetic documents."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path

from PIL import ImageDraw, ImageFont

from operia.dataset import FONT_DIR
from operia.invoice_inference import inference
from operia.number_pilot_cases import make_image
from operia.pilot import overlap

SCENARIOS = (
    "date_only", "purchase_order_only", "both_only", "number_and_date",
    "number_and_purchase_order", "same_value_as_date", "same_value_as_purchase_order", "column_and_date",
)


def fixture(scenario, index):
    normal_number = f"INV-{64300+index}"
    date = f"{14+index:02}/08/2026"
    po = f"{27+index}-{88000+index}"
    expected = normal_number
    if scenario in ("date_only", "purchase_order_only", "both_only"):
        expected = None
    elif scenario == "same_value_as_date":
        expected = date
    elif scenario == "same_value_as_purchase_order":
        expected = po
    raster = make_image(normal_number, "missing", index)
    draw = ImageDraw.Draw(raster)
    draw.rectangle((31, 92, 745, 195), fill=255)
    font = ImageFont.truetype(str(FONT_DIR / ("DejaVuSans.ttf" if index % 2 else "DejaVuSerif.ttf")), 21)

    def put(x, y, text):
        draw.text((x, y), text, font=font, fill=20)
        return list(draw.textbbox((x, y), text, font=font))

    x, top = 36 + (index % 3) * 7, 94 + index % 4
    number_label = "Invoice number:"
    put(x, top, number_label if scenario != "column_and_date" else "Invoice number")
    invoice_box = None
    if expected is not None:
        value_x = 350 if scenario == "column_and_date" else x + round(draw.textlength(number_label + " ", font=font))
        invoice_box = put(value_x, top, expected)
    if expected is None or scenario == "column_and_date":
        put(622, top, "Reference")
    competitors = {}
    if scenario not in ("purchase_order_only", "number_and_purchase_order", "same_value_as_purchase_order"):
        label = "Due date" if index % 2 and scenario not in ("column_and_date", "same_value_as_date") else "Issue date"
        label_box = put(x, top + 34, label)
        competitors["date"] = (label_box, put(355 if index % 2 else 320, top + 34, date))
    if scenario in ("purchase_order_only", "both_only", "number_and_purchase_order", "same_value_as_purchase_order"):
        y = top + (68 if scenario == "both_only" else 34)
        label_box = put(x, y, ("Purchase order:", "PO Number:", "P.O.")[index % 3])
        competitors["purchase_order"] = (label_box, put(355 if index % 2 else 320, y, po))
    png = BytesIO()
    raster.save(png, format="PNG")
    return png.getvalue(), expected, invoice_box, competitors


def assess(item, expected, invoice_box, competitors):
    value, box = item["value"], item["evidence_box"]
    correct = value == expected and (value is None or overlap(box, invoice_box))
    competing = next((role for role, regions in competitors.items()
                      if not correct and any(overlap(box, region) for region in regions)), None)
    return dict(correct=correct, abstained=value is None, competing=competing, value=value, box=box)


def evaluate(task):
    scenario, index = task
    data, expected, box, competitors = fixture(scenario, index)
    results = {}
    for enabled in (False, True):
        item = inference(data, mode="ocr", inspect_text=False, number_role_guard=enabled,
                         number_reference_guard=False,
                         number_label_review=True, number_header_review=True)["fields"]["invoice_number"]
        results["after" if enabled else "before"] = assess(item, expected, box, competitors)
    return dict(scenario=scenario, index=index, sha256=hashlib.sha256(data).hexdigest(), **results)


def summarize(rows, roles=("date", "purchase_order")):
    total = dict(
        documents=len(rows),
        before_correct=sum(row["before"]["correct"] for row in rows),
        after_correct=sum(row["after"]["correct"] for row in rows),
        after_wrong_suggestions=sum(not row["after"]["correct"] and not row["after"]["abstained"] for row in rows),
        lost_correct=sum(row["before"]["correct"] and not row["after"]["correct"] for row in rows),
        new_wrong_suggestions=sum(
            not row["after"]["correct"] and not row["after"]["abstained"]
            and (row["before"]["value"], row["before"]["box"]) != (row["after"]["value"], row["after"]["box"])
            for row in rows
        ),
        recovered_correct=sum(not row["before"]["correct"] and row["after"]["correct"] for row in rows),
    )
    for stage in ("before", "after"):
        for role in roles:
            total[f"{stage}_{role}_confusions"] = sum(row[stage]["competing"] == role for row in rows)
    return total


def run(jobs, offset):
    tasks = [(scenario, index) for scenario in SCENARIOS for index in range(offset, offset+8)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(evaluate, tasks))
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Repeated synthetic fixture")
    total = summarize(rows)
    return dict(
        offset=offset, total=total,
        by_scenario={scenario: summarize([row for row in rows if row["scenario"] == scenario]) for scenario in SCENARIOS},
        documents=[{k: row[k] for k in ("scenario", "index", "sha256")} for row in rows],
        passes=(total["before_date_confusions"] > 0 and total["before_purchase_order_confusions"] > 0
                and not any(total[key] for key in ("after_date_confusions", "after_purchase_order_confusions",
                                                   "lost_correct", "new_wrong_suggestions"))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--offset", type=int, choices=(0, 8), default=8)
    args = parser.parse_args()
    report = run(args.jobs, args.offset)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passes"]:
        raise SystemExit("The invoice-number role gates failed")
