"""Pair localized invoice-number rules against the existing OCR pipeline."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from operia.dataset import FONT_DIR
from operia.invoice_inference import inference
from operia.invoice_io import canonical_box, pdf_page, route
from operia.number_locale_benchmark import LANGUAGES, RESERVED as PREVIOUS_LAYOUTS
from operia.number_locale_benchmark import measure, png, synthetic, wrong_region
from operia.pilot import overlap

LAYOUTS = ("divided_header", "side_panel", "bordered_cells", "document_grid")
SCENARIOS = ("serial", "number", "series", "slash", "same_as_order", "blank", "competing_numbers", "foreign_id")
SIZE = (1040, 940)


def fixture(language, layout, scenario):
    index = SCENARIOS.index(scenario)
    layout_index = LAYOUTS.index(layout)
    title, labels, _, order, reference, item, amount, tax, total = LANGUAGES[language]
    raster = Image.new("L", SIZE, 255)
    draw = ImageDraw.Draw(raster)
    family = "DejaVuSans" if layout in ("divided_header", "document_grid") else "DejaVuSerif"
    font = ImageFont.truetype(str(FONT_DIR / f"{family}.ttf"), 26 - layout_index)
    heading = ImageFont.truetype(str(FONT_DIR / f"{family}.ttf"), 39)

    def put(x, y, text, face=font):
        draw.text((x, y), text, font=face, fill=24)
        return canonical_box(draw.textbbox((x, y), text, font=face), *SIZE)

    label = labels[(index + layout_index) % len(labels)]
    date_label = (
        ("Fecha de expedición:", "Fecha de vencimiento:", "Fecha de emisión:", "Fecha de vencimiento:")
        if language == "es" else
        ("Data de emissão:", "Data de vencimento:", "Data de emissão:", "Data de vencimento:")
    )[layout_index]
    date = (f"{12+index:02}/11/2026", f"2026-11-{12+index:02}", f"{12+index:02}.11.2026",
            f"{12+index:02}-11-2026")[layout_index]
    po = f"OC-{49380 + index + 20 * layout_index}"
    number = (f"AB-{80270 + layout_index}", f"001{974 + layout_index}", f"B-14-{62830 + layout_index}",
              f"FT/2026/{7840 + layout_index}", po, None, None, None)[index]
    put(54, 24, title, heading)
    put(54, 87, "Mercado Central")
    put(55, 560, item)
    put(766, 560, amount)
    draw.line((53, 604, 986, 604), fill=142, width=2)
    put(55, 632, "Material")
    put(766, 632, "176,00")
    put(766, 735, f"{tax}: 36,96")
    put(766, 795, f"{total}: 212,96")
    put(55, 858, f"Lote: L-{layout_index + 3}{index:02}")
    competitors = {"date": [], "purchase_order": [], "reference": []}

    def field(role, label_text, pos, value, value_pos):
        competitors[role] += [put(*pos, label_text), put(*value_pos, value)]

    if layout == "divided_header":
        x, y = 62, 154 + 2 * index
        value_x, value_y = x + round(draw.textlength(label + " ", font=font)), y
        field("date", date_label, (560, y), date, (845, y))
        field("purchase_order", order, (62, y + 82), po, (360, y + 82))
    elif layout == "side_panel":
        x, y = 642, 82 + 3 * index
        value_x, value_y = 642, y + 55
        draw.line((613, 70, 613, 270), fill=130, width=2)
        field("date", date_label, (62, 162), date, (330, 162))
        field("purchase_order", order, (62, 237), po, (330, 237))
    elif layout == "bordered_cells":
        x, y = 64, 181 + 2 * index
        value_x, value_y = 64, y + 51
        draw.rectangle((48, y - 10, 992, y + 92), outline=180, width=2)
        field("date", date_label, (385, y), date, (385, value_y))
        field("purchase_order", order, (708, y), po, (708, value_y))
    else:
        x, y = 60, 186 + 2 * index
        value_x, value_y = 383, y
        field("date", date_label, (60, y + 57), date, (383, y + 57))
        field("purchase_order", order, (60, y + 116), po, (383, y + 116))
    put(x, y, label)
    box = put(value_x, value_y, number) if number else None
    if scenario == "competing_numbers":
        put(545, 360, f"{labels[0]} AB-10285")
        put(545, 409, f"{labels[1]} AB-10286")
    if scenario == "foreign_id":
        field("reference", reference, (535, 290), "WEB-80824", (808, 290))
        put(55, 385, "Folio fiscal: 3A89DB72" if language == "es" else "Chave de acesso: 3A89DB72")
    return png(raster), dict(
        id=f"{language}-{layout}-{scenario}", language=language, layout=layout, scenario=scenario,
        number=number, box=box, competitors=competitors,
    )


def compare(task):
    cohort, args = task
    if cohort == "public":
        root, truth = args
        data = (root / truth["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != truth["sha256"]:
            raise ValueError(f"Unexpected public input {truth['id']}")
        if data.startswith(b"%PDF-"):
            with pdf_page(data, inspect_text=False) as (raster, _, _):
                data = png(raster)
    else:
        data, truth = (fixture if cohort == "reserved" else synthetic)(*args)
    doc = route(data, "ocr", inspect_text=False)
    read = any(token["text"] == truth["number"] and overlap(token["image_box"], truth["box"])
               for token in doc["tokens"])
    outcomes = {}
    before = None
    with patch("operia.invoice_inference.route", return_value=doc):
        for stage, enabled in (("before", False), ("after", True)):
            result = inference(data, mode="ocr", number_label_review=True, number_header_review=True,
                               number_locale_rules=enabled)
            outcome = measure(result, truth["number"], truth["box"], read)
            fields = result["fields"]
            item = fields["invoice_number"]
            outcomes[stage] = dict(outcome=outcome, value=item["value"], box=item["evidence_box"],
                                   wrong_region=wrong_region(result, outcome, truth.get("competitors", {})))
            if stage == "before":
                before = fields
    other_fields_changed = any(value != fields[field] for field, value in before.items()
                               if field != "invoice_number")
    return dict(id=truth["id"], language=truth["language"], layout=truth["layout"],
                scenario=truth.get("scenario"), sha256=hashlib.sha256(data).hexdigest(),
                other_fields_changed=other_fields_changed, **outcomes)


CORRECT = frozenset(("correct_number", "correct_blank"))
WRONG = frozenset(("false_positive_on_blank", "wrong_suggestion"))


def summarize(rows):
    return dict(
        documents=len(rows),
        expected_numbers=sum(row["after"]["outcome"] not in {"correct_blank", "false_positive_on_blank"} for row in rows),
        before_correct=sum(row["before"]["outcome"] in CORRECT for row in rows),
        after_correct=sum(row["after"]["outcome"] in CORRECT for row in rows),
        before_numbers=sum(row["before"]["outcome"] == "correct_number" for row in rows),
        after_numbers=sum(row["after"]["outcome"] == "correct_number" for row in rows),
        before_date_confusions=sum(row["before"]["wrong_region"] == "date" for row in rows),
        after_date_confusions=sum(row["after"]["wrong_region"] == "date" for row in rows),
        after_incorrect_suggestions=sum(row["after"]["outcome"] in WRONG for row in rows),
        lost_correct=sum(row["before"]["outcome"] in CORRECT and row["after"]["outcome"] not in CORRECT for row in rows),
        new_incorrect=sum(row["after"]["outcome"] in WRONG and row["before"] != row["after"] for row in rows),
        other_fields_changed=sum(row["other_fields_changed"] for row in rows),
    )


def run(jobs, cohort, public_manifest, public_root):
    if cohort == "reserved":
        cases = [(language, layout, scenario)
                 for language in LANGUAGES for layout in LAYOUTS for scenario in SCENARIOS]
    else:
        variant = int(cohort == "date_challenge")
        cases = [(language, layout, index, variant)
                 for language in LANGUAGES for layout in PREVIOUS_LAYOUTS for index in range(6)]
    tasks = [(cohort, args) for args in cases]
    external = json.loads(public_manifest.read_text()) if public_manifest else []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(compare, tasks))
        public = list(pool.map(compare, [("public", (public_root, truth)) for truth in external]))
    if len({row["sha256"] for row in rows + public}) != len(rows + public):
        raise ValueError("Repeated fixture")
    total = summarize(rows)
    languages = {language: summarize([row for row in rows if row["language"] == language]) for language in LANGUAGES}
    passes = (total["before_date_confusions"] > 0
              and not any(total[key] for key in ("after_date_confusions", "new_incorrect", "lost_correct",
                                                  "other_fields_changed"))
              and all(metrics["after_numbers"] > metrics["before_numbers"] for metrics in languages.values()))
    return dict(cohort=cohort, total=total, by_language=languages, documents=rows,
                public=dict(total=summarize(public), documents=public), passes=passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("previous", "reserved", "date_challenge"), default="reserved")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--public-manifest", type=Path)
    parser.add_argument("--public-root", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if bool(args.public_manifest) != bool(args.public_root):
        parser.error("--public-manifest and --public-root must be set together")
    report = run(args.jobs, args.cohort, args.public_manifest, args.public_root)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.check and not report["passes"]:
        raise SystemExit("The localized invoice-number gates failed")
