"""Measure invoice-number extraction and OCR on Spanish and Portuguese layouts."""
import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from operia.dataset import FONT_DIR
from operia.external_header_benchmark import inside_region
from operia.invoice_inference import inference
from operia.invoice_io import canonical_box, pdf_page, route
from operia.pilot import overlap

SIZE = (1000, 860)
DEVELOPMENT = ("inline", "stacked")
RESERVED = ("right_header", "metadata_grid", "two_column", "number_stamp")
PAGES_PER_LAYOUT = 6
LANGUAGES = {
    "es": ("FACTURA", ("Número de factura:", "N.º de factura:", "Factura N°:", "Folio:"),
           "Fecha de emisión:", "Orden de compra:", "Referencia:", "Servicio", "Importe", "Impuesto", "Total"),
    "pt": ("FATURA", ("Número da fatura:", "N.º da fatura:", "Fatura nº:", "Nº da nota fiscal:"),
           "Data de emissão:", "Pedido de compra:", "Referência:", "Serviço", "Valor", "Imposto", "Total"),
}


def png(raster):
    output = BytesIO()
    raster.save(output, format="PNG")
    return output.getvalue()


def synthetic(language, layout, index, variant=0):
    title, labels, date, order, reference, item, amount, tax, total = LANGUAGES[language]
    raster = Image.new("L", SIZE, 255)
    draw = ImageDraw.Draw(raster)
    family = "DejaVuSans" if layout in ("inline", "right_header", "two_column") else "DejaVuSerif"
    font = ImageFont.truetype(str(FONT_DIR / f"{family}.ttf"), 25 if layout != "number_stamp" else 20)
    headline = ImageFont.truetype(str(FONT_DIR / f"{family}.ttf"), 38)
    date_value = f"{10 + index:02}/{7 + variant:02}/2026"
    po_value = f"OC-{58100 + 133 * variant + index}"
    competitors = {"date": [], "purchase_order": [], "reference": []}

    def put(x, y, text, face=font):
        draw.text((x, y), text, font=face, fill=28)
        box = draw.textbbox((x, y), text, font=face)
        for role, label_text, value in (("date", date, date_value), ("purchase_order", order, po_value),
                                        ("reference", reference, None)):
            if text.startswith(label_text) or text == value:
                competitors[role].append(canonical_box(box, *SIZE))
        return box

    serial = index + 29 * variant
    number = (f"AB-{30140 + serial}", f"000{742 + serial}", f"A-0003-{86000 + serial}",
              f"FT/2026/{524 + serial}", None, None)[index]
    label = labels[(index + (DEVELOPMENT + RESERVED).index(layout)) % len(labels)]
    put(50, 26, title, headline)
    put(50, 95, "Empresa Modelo")
    put(50, 440, item)
    put(744, 440, amount)
    draw.line((50, 485, 950, 485), fill=150, width=2)
    put(50, 515, "Material")
    put(744, 515, "150,00")
    put(744, 645, f"{tax}: 31,50")
    put(744, 695, f"{total}: 181,50")
    put(50, 785, f"{reference} {layout.upper()}-{index:02}")
    if layout == "inline":
        x, y = 50, 154 + 4 * index
        value_x, value_y = x + round(draw.textlength(label + " ", font=font)), y
        put(x, y + 57, f"{date} {date_value}")
        put(x, y + 110, f"{order} {po_value}")
    elif layout == "stacked":
        x, y = 50, 158
        value_x, value_y = x, y + 37 + index
        put(470, y, date)
        put(470, value_y, date_value)
        put(50, y + 113, f"{order} {po_value}")
    elif layout == "right_header":
        x, y = 470, 80 + 3 * index
        value_x, value_y = x + round(draw.textlength(label + " ", font=font)), y
        put(x, y + 58, f"{date} {date_value}")
        put(50, 251, f"{order} {po_value}")
    elif layout == "metadata_grid":
        x, y = 52, 187
        value_x, value_y = x, 232 + index
        for left, heading, value in ((365, date, date_value), (670, order, po_value)):
            put(left, y, heading)
            put(left, value_y, value)
        draw.line((50, 278, 950, 278), fill=125, width=2)
    elif layout == "two_column":
        x, y = 50, 181 + 3 * index
        value_x, value_y = 360, y
        put(715, y, reference)
        put(50, y + 59, date)
        put(360, y + 59, date_value)
        put(50, y + 115, order)
        put(360, y + 115, po_value)
    else:
        x, y = 716, 150 + 2 * index
        value_x, value_y = 716, y + 38
        draw.rectangle((688, y - 14, 948, y + 85), outline=155, width=2)
        put(50, 210, f"{date} {date_value}")
        put(50, 263, f"{order} {po_value}")
    label_box = canonical_box(put(x, y, label), *SIZE)
    box = canonical_box(put(value_x, value_y, number), *SIZE) if number else None
    fixture_id = f"{language}-{layout}-{index}" if variant == 0 else f"{language}-{layout}-{index}-v{variant}"
    return png(raster), dict(
        id=fixture_id, language=language, layout=layout,
        number=number, box=box, label=label, label_box=label_box, competitors=competitors,
    )


def fold(text):
    return "".join(char.casefold() for char in unicodedata.normalize("NFKD", text) if char.isalnum())


def label_read(tokens, label, box):
    if box is None:
        return None
    left, top, right, bottom = box
    words = []
    for token in tokens:
        x, y, r, b = token["image_box"]
        if left - 4 <= (x + r) / 2 <= right + 4 and top - 4 <= (y + b) / 2 <= bottom + 4:
            words.append((x, token["text"]))
    return fold(" ".join(word for _, word in sorted(words))) == fold(label)


def measure(result, number, box, read):
    answer = result["fields"]["invoice_number"]
    prediction = answer["value"]
    if number is None:
        return "correct_blank" if prediction is None else "false_positive_on_blank"
    if prediction == number and overlap(answer["evidence_box"], box):
        return "correct_number"
    if prediction is not None:
        return "wrong_suggestion"
    if not read:
        return "abstained_value_not_read"
    candidates = [item for item in result["candidates"]
                  if item["field"] == "invoice_number" and item["value"] == number and overlap(item["box"], box)]
    if not candidates:
        return "abstained_no_grounded_candidate"
    if all(item["rule_rejection"] is not None for item in candidates):
        return "abstained_candidate_without_rule_support"
    return "abstained_despite_rule_candidate"


def wrong_region(result, outcome, competitors):
    if outcome not in ("wrong_suggestion", "false_positive_on_blank"):
        return None
    box = result["fields"]["invoice_number"]["evidence_box"]
    for role, regions in competitors.items():
        if box and any(inside_region(box, region) for region in regions):
            return role
    return "other"


def evaluate(task):
    source, spec = task
    if source == "synthetic":
        data, truth = synthetic(*spec)
        source_hash = None
    else:
        root, truth = spec
        data = (root / truth["path"]).read_bytes()
        source_hash = hashlib.sha256(data).hexdigest()
        if source_hash != truth["sha256"]:
            raise ValueError(f"Unexpected bytes for {truth['id']}")
        if data.startswith(b"%PDF-"):
            with pdf_page(data, inspect_text=False) as (raster, _, _):
                data = png(raster)
    doc = route(data, "ocr", inspect_text=False)
    number, box = truth["number"], truth["box"]
    read = None if number is None else any(
        token["text"] == number and overlap(token["image_box"], box) for token in doc["tokens"]
    )
    # Share the actual page OCR across the pair. Ranking and the optional header reread run normally.
    decisions = {}
    with patch("operia.invoice_inference.route", return_value=doc):
        for mode, pilot in (("default", False), ("pilot", True)):
            result = inference(data, mode="ocr", number_label_review=pilot, number_header_review=pilot,
                               number_locale_rules=False)
            decisions[mode] = measure(result, number, box, read)
            decisions[f"{mode}_wrong_region"] = wrong_region(result, decisions[mode], truth.get("competitors", {}))
    return dict(
        id=truth["id"], language=truth["language"], layout=truth["layout"],
        sha256=hashlib.sha256(data).hexdigest(), source_sha256=source_hash,
        value_read=read, label_read=label_read(doc["tokens"], truth.get("label"), truth.get("label_box")),
        **decisions,
    )


def summarize(rows):
    outcomes = {}
    for mode in ("default", "pilot"):
        outcomes[mode] = dict(Counter(row[mode] for row in rows))
        outcomes[f"{mode}_wrong_regions"] = dict(Counter(
            row[f"{mode}_wrong_region"] for row in rows if row[f"{mode}_wrong_region"]
        ))
    return dict(
        documents=len(rows),
        expected_numbers=sum(row["value_read"] is not None for row in rows),
        value_read=sum(row["value_read"] is True for row in rows),
        labels_scored=sum(row["label_read"] is not None for row in rows),
        label_read=sum(row["label_read"] is True for row in rows),
        **outcomes,
    )


def run(split, jobs, public_manifest=None, public_root=None):
    layouts = DEVELOPMENT if split == "development" else RESERVED
    tasks = [("synthetic", (language, layout, index))
             for language in LANGUAGES for layout in layouts for index in range(PAGES_PER_LAYOUT)]
    public = json.loads(public_manifest.read_text()) if public_manifest else []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(evaluate, tasks))
        external = list(pool.map(evaluate, [("public", (public_root, truth)) for truth in public]))
    if len({row["sha256"] for row in rows + external}) != len(rows + external):
        raise ValueError("Repeated fixture")
    return dict(
        split=split,
        synthetic_by_language={language: summarize([row for row in rows if row["language"] == language])
                               for language in LANGUAGES},
        synthetic_by_layout={layout: summarize([row for row in rows if row["layout"] == layout])
                             for layout in layouts},
        synthetic=rows,
        public=external,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "reserved"), default="reserved")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--public-manifest", type=Path)
    parser.add_argument("--public-root", type=Path)
    args = parser.parse_args()
    if bool(args.public_manifest) != bool(args.public_root):
        parser.error("--public-manifest and --public-root must be set together")
    report = run(args.split, args.jobs, args.public_manifest, args.public_root)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
