"""Evaluate experimental DANFE and DANFSe number regions on paired OCR."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from operia.dataset import FONT_DIR
from operia.external_header_benchmark import inside_region
from operia.invoice_inference import inference
from operia.invoice_io import canonical_box, pdf_page, route
from operia.number_brazil_locator import locate_and_read
from operia.number_locale_benchmark import png
from operia.pilot import overlap

TYPES = ("danfe", "danfse")
PROFILES = ("clean", "grouped", "jpeg", "wrapped_key", "empty", "right_cut", "bottom_cut", "competing")
ROOT = Path(__file__).resolve().parents[1]
SIZE = (1090, 1020)
FIXTURE_VERSION = 2


def fixture(kind, layout, profile):
    raster = Image.new("L", SIZE, 255)
    draw = ImageDraw.Draw(raster)
    sans = FONT_DIR / ("DejaVuSans.ttf" if layout % 2 == 0 else "DejaVuSerif.ttf")
    title = ImageFont.truetype(str(sans), 31)
    label_font = ImageFont.truetype(str(sans), (19, 22, 20, 23, 20, 21, 22, 19, 20, 21)[layout])
    value_font = ImageFont.truetype(str(sans), (19, 21, 18, 23, 22, 19, 20, 20, 22, 21)[layout])
    number = str(726181 + layout * 398 + PROFILES.index(profile) * 71)
    if profile == "grouped":
        number = "000" + number
    if kind == "danfse" and profile == "wrapped_key":
        number = "31" + number
    known = number if profile not in ("empty", "right_cut", "bottom_cut", "competing") else None
    shown = number if profile != "empty" else ""
    if kind == "danfe" and profile == "grouped":
        shown = ".".join(number[i:i+3] for i in range(0, len(number), 3))

    def put(x, y, text, font=label_font):
        draw.text((x, y), text, fill=24, font=font)
        return draw.textbbox((x, y), text, font=font)

    body_x = (54, 86, 112, 40, 67, 128, 36, 77, 101, 49)[layout]
    header_y = (106, 111, 123, 106, 129, 116, 133, 104, 127, 114)[layout]
    sample = PROFILES.index(profile)
    put(body_x, 19, "DANFE" if kind == "danfe" else "DANFSe", title)
    put(645, 23, f"MODELO SEM VALOR FISCAL {layout}-{sample}")
    key = "352611230104050009785500" + str(70000000000000000000 + layout * 134130 + sample)
    key_boxes = []

    def access_row(y):
        label_box = put(body_x, y, "CHAVE DE ACESSO")
        x = label_box[2] + 28
        chunks = [key[i:i+8] for i in range(0, len(key), 8)] if profile == "wrapped_key" else [key]
        for chunk in chunks:
            key_box = put(x, y, chunk, value_font)
            key_boxes.append(key_box)
            x = key_box[2] + 13
        if key_boxes[-1][2] >= SIZE[0] or key_boxes[0][0] <= label_box[2]:
            raise ValueError("Access key text does not fit its annotated row")

    if kind == "danfe":
        x_value = (317, 383, 422, 286, 339, 438, 359, 304, 449, 386)[layout]
        x_series = (625, 697, 743, 617, 716, 779, 679, 653, 739, 708)[layout]
        put(body_x, header_y, "NÚMERO DA NF-e" if layout in (2, 5, 8) else "NÚMERO")
        box = put(x_value, header_y, shown, value_font)
        put(x_series, header_y, "SÉRIE")
        put(x_series + 128, header_y, "10", value_font)
        if layout not in (2, 4, 8):
            left_line = x_value - 42
            for x in (left_line, x_series - 37):
                draw.line((x, header_y - 7, x, header_y + 35), fill=100, width=2)
            for y in (header_y - 7, header_y + 35):
                draw.line((body_x - 8, y, 971, y), fill=100, width=2)
        put(body_x, header_y - 35, "TIPO NF")
        put(x_series, header_y - 35, "EMISSÃO")
        access_row(header_y + 48)
        put(body_x, header_y + 87, "PROTOCOLO")
        put(x_value, header_y + 87, "53462479484")
        if profile == "competing":
            put(body_x, header_y + 124, "NÚMERO")
            put(x_value, header_y + 124, "810729")
            put(x_series, header_y + 124, "SÉRIE")
    else:
        x_value, x_neighbor = body_x, (425, 492, 381, 476, 453, 519, 400, 461, 425, 529)[layout]
        access_row(header_y - 40)
        put(x_value, header_y, "NÚMERO DA NFS-e")
        put(x_neighbor, header_y, "DATA E HORA" if layout in (2, 4, 6, 8) else "COMPETÊNCIA")
        put(x_neighbor, header_y + 24, "15/11/2026", value_font)
        box = put(x_value, header_y + 24, shown, value_font)
        put(x_value, header_y + 65, "NÚMERO DA DPS")
        put(x_value, header_y + 92, "534329", value_font)
        put(x_neighbor, header_y + 65, "SÉRIE DA DPS")
        if profile == "competing":
            put(x_value, header_y + 130, "NÚMERO DA NFS-e")
            put(x_neighbor, header_y + 130, "COMPETÊNCIA")
            put(x_value, header_y + 154, "292168", value_font)
            put(x_value, header_y + 189, "EMITENTE DA NFS-e")
    put(body_x, 475, "SERVIÇOS E PRODUTOS")
    put(680, 475, "VALOR TOTAL")
    put(body_x, 550, "Material de teste")
    put(680, 550, "236,00")
    crop = SIZE
    if profile == "right_cut":
        crop = (int((box[0] + box[2])/2), SIZE[1])
    elif profile == "bottom_cut":
        crop = (SIZE[0], int((box[1] + box[3])/2))
    if crop != SIZE:
        raster = raster.crop((0, 0, *crop))
    if profile == "jpeg":
        raster = raster.resize(tuple(round(value * .64) for value in crop), Image.Resampling.LANCZOS)
        output = BytesIO()
        raster.save(output, format="JPEG", quality=42)
        data = output.getvalue()
    else:
        data = png(raster)
    return data, dict(id=f"{kind}-{layout}-{profile}-v{FIXTURE_VERSION}", kind=kind, profile=profile, layout=layout,
                      number=known, box=canonical_box(box, *SIZE) if known is not None else None,
                      access=[canonical_box(b, *crop) for b in key_boxes])


def load(task):
    kind, layout, profile, public_root = task
    if layout is not None:
        return fixture(kind, layout, profile)
    manifest = json.loads((ROOT / "reports/ml_v4/invoice_number_locale_public.json").read_text())
    truth = next(doc for doc in manifest if doc["id"] == f"sped-da-{kind}")
    data = (public_root / truth["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != truth["sha256"]:
        raise ValueError(f"Unexpected source bytes for {truth['id']}")
    if data.startswith(b"%PDF-"):
        with pdf_page(data, inspect_text=False) as (raster, _, _):
            data = png(raster)
    return data, dict(truth, kind=kind, profile="public", access=[])


def result(candidate, truth):
    value = candidate["value"] if candidate else None
    box = candidate["box"] if candidate else None
    correct = value == truth["number"] and (value is None or overlap(box, truth["box"]))
    access = any(inside_region(box, region) for region in truth["access"])
    return dict(correct=correct, suggested=value is not None, value=value, box=box, access_key=access)


def evaluate(task):
    data, truth = load(task)
    doc = route(data, "ocr", inspect_text=False)
    with patch("operia.invoice_inference.route", return_value=doc):
        baseline = inference(data, mode="ocr", number_label_review=True,
                             number_header_review=True)["fields"]["invoice_number"]
    item = {"value": baseline["value"], "box": baseline["evidence_box"]} if baseline["value"] is not None else None
    start = perf_counter()
    suggestion = locate_and_read(doc["raster"]) if item is None else None
    elapsed = (perf_counter() - start) * 1000
    return dict(id=truth["id"], kind=truth["kind"], profile=truth["profile"], layout=truth["layout"],
                sha256=hashlib.sha256(data).hexdigest(), expected=truth["number"] is not None,
                added_ms=round(elapsed, 2), tried=item is None, before=result(item, truth),
                after=result(item or suggestion, truth))


def summarize(rows):
    elapsed = sorted(row["added_ms"] for row in rows if row["tried"])
    totals = dict(
        documents=len(rows),
        expected_numbers=sum(row["expected"] for row in rows),
        before_correct_numbers=sum(row["expected"] and row["before"]["correct"] for row in rows),
        after_correct_numbers=sum(row["expected"] and row["after"]["correct"] for row in rows),
        new_wrong=sum(row["after"] != row["before"] and not row["after"]["correct"] for row in rows),
        access_key_suggestions=sum(row["after"]["access_key"] for row in rows),
        on_cut_locations=sum(row["after"]["suggested"] and row["profile"].endswith("_cut") for row in rows),
        lost_correct=sum(row["before"]["correct"] and not row["after"]["correct"] for row in rows),
        p95_extra_ms=elapsed[(95*len(elapsed)+99)//100-1] if elapsed else None,
    )
    return totals


def run(public_root, split, jobs):
    layouts = (0,) if split == "development" else (1, 2, 3)
    tasks = [(kind, layout, profile, None) for kind in TYPES for layout in layouts for profile in PROFILES]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(evaluate, tasks))
        public = list(pool.map(evaluate, [(kind, None, "public", public_root) for kind in TYPES]))
    if len({row["sha256"] for row in rows + public}) != len(rows + public):
        raise ValueError("Repeated rendered document")
    total = summarize(rows)
    by_kind = {kind: summarize([row for row in rows if row["kind"] == kind]) for kind in TYPES}
    passes = (
        all(row["after"]["correct"] for row in public)
        and all(metrics["after_correct_numbers"] - metrics["before_correct_numbers"] >= 3
                for metrics in by_kind.values())
        and not any(total[key] for key in ("new_wrong", "access_key_suggestions", "on_cut_locations", "lost_correct"))
    )
    return dict(split=split, jobs=jobs, total=total, by_kind=by_kind,
                documents=rows, public=dict(total=summarize(public), documents=public), passes=passes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", required=True, type=Path)
    parser.add_argument("--split", choices=("development", "reserved"), default="reserved")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run(args.public_root, args.split, args.jobs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.check and not report["passes"]:
        raise SystemExit("The experimental Brazil locator gates failed")
