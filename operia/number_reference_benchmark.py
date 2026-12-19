"""Compare Reference-label handling on paired synthetic invoices with real OCR."""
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
from operia.number_role_benchmark import assess, fixture as role_fixture, summarize

SCENARIOS = (
    "label_only", "label_with_colon", "customer_reference_label", "label_on_next_row",
    "alphanumeric", "identifier_contains_reference", "letters_only", "same_text_inline",
)


def fixture(scenario, index):
    raster = make_image("", "missing", index)
    draw = ImageDraw.Draw(raster)
    draw.rectangle((31, 90, 752, 194), fill=255)
    font = ImageFont.truetype(str(FONT_DIR / ("DejaVuSans.ttf" if index % 2 else "DejaVuSerif.ttf")), 21)

    def put(x, y, text):
        draw.text((x, y), text, font=font, fill=20)
        return list(draw.textbbox((x, y), text, font=font))

    x, y = 38 + 8 * (index % 5), 94 + index % 7
    label = ("Invoice number:", "Invoice ID:")[index % 2]
    put(x, y, label)
    reference = ("Reference", "REFERENCE")[index % 2]
    if scenario in ("label_with_colon", "letters_only"):
        reference += ":"
    elif scenario == "customer_reference_label":
        reference = "Customer " + reference
    ref_box = put(470 + 11 * (index % 4), y + (29 if scenario == "label_on_next_row" else 0), reference)
    expected = {
        "alphanumeric": f"BC-{30000 + index}",
        "identifier_contains_reference": f"REFERENCE-{400 + index}",
        "letters_only": ("AXION", "BETAMAX", "DELTA", "KAPPA")[index % 4],
        "same_text_inline": reference,
    }.get(scenario)
    box = put(x + round(draw.textlength(label + " ", font=font)), y, expected) if expected else None
    put(560, 443, f"Batch {5000 + index}")
    output = BytesIO()
    raster.save(output, format="PNG")
    return output.getvalue(), expected, box, {"reference": [ref_box]}


def evaluate(task):
    scenario, index = task
    if scenario == "previous_regression":
        data, expected, box, _ = role_fixture("purchase_order_only", index)
        competitors = {"reference": [[622, 94, 745, 123]]}
    else:
        data, expected, box, competitors = fixture(scenario, index)
    results = {}
    for stage, enabled in (("before", False), ("after", True)):
        fields = inference(data, mode="ocr", inspect_text=False, number_reference_guard=enabled,
                           number_label_review=True, number_header_review=True)["fields"]
        results[stage] = assess(fields.pop("invoice_number"), expected, box, competitors)
        if stage == "before":
            other_fields = fields
    return dict(scenario=scenario, index=index, sha256=hashlib.sha256(data).hexdigest(),
                other_fields_changed=other_fields != fields, **results)


def score(rows):
    result = summarize(rows, roles=("reference",))
    result["other_fields_changed"] = sum(row["other_fields_changed"] for row in rows)
    return result


def run(jobs, offset):
    tasks = [(scenario, index) for scenario in SCENARIOS for index in range(offset, offset + 8)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        regression, *rows = pool.map(evaluate, [("previous_regression", 11), *tasks])
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Repeated synthetic fixture")
    total = score(rows)
    by_scenario = {scenario: score([row for row in rows if row["scenario"] == scenario]) for scenario in SCENARIOS}
    passes = (
        regression["before"]["competing"] == "reference" and regression["after"]["correct"]
        and not regression["other_fields_changed"] and total["before_reference_confusions"] > 0
        and not any(total[key] for key in ("after_reference_confusions", "lost_correct",
                                           "new_wrong_suggestions", "other_fields_changed"))
        and all(by_scenario[scenario]["after_correct"] > 0 for scenario in SCENARIOS[4:])
    )
    return dict(offset=offset, total=total, by_scenario=by_scenario, previous_regression=regression,
                documents=[{key: row[key] for key in ("scenario", "index", "sha256")} for row in rows],
                passes=passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--offset", type=int, choices=(0, 8), default=8)
    args = parser.parse_args()
    report = run(args.jobs, args.offset)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passes"]:
        raise SystemExit("The Reference-label gates failed")
