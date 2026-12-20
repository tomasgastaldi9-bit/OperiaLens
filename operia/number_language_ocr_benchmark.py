"""Compare language packs and bounded crop rereads for localized invoices."""
import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from io import BytesIO
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from PIL import Image, ImageFilter

from operia.audit_ocr import Configuration, read
from operia.dataset import SIZE
from operia.date_reread import crop_bounds, date_crop
from operia.invoice_inference import inference
from operia.invoice_io import pdf_page, route
from operia.number_edge_guard import RIGHT_MARGIN
from operia.number_locale_benchmark import LANGUAGES, png
from operia.number_localized import (
    ID_VALUE, LOCAL_DATE, horizontal_tokens, localized_number_evidence, localized_rows, vertical_token,
)
from operia.number_localized_benchmark import LAYOUTS, SCENARIOS, fixture
from operia.number_role_evidence import competing_number_evidence
from operia.number_word_confirmation import confirmation_from_tokens
from operia.ocr import recognize
from operia.pilot import overlap

PACKS = {"es": "spa", "pt": "por"}
PROFILES = ("jpeg_55", "blur")
MODES = ("eng", "locale", "locale_crop")
ROOT = Path(__file__).resolve().parents[1]
TESSDATA = {
    "eng": "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
    "spa": "6f2e04d02774a18f01bed44b1111f2cd7f3ba7ac9dc4373cd3f898a40ea6b464",
    "por": "c4932b937207a9514b7514d518b931a99938c02a28a5a5a553f8599ed58b7deb",
}
MODEL_REVISION = "87416418657359cb625c412a48b6e1d6d41c29bd"


def degrade(data, profile):
    with Image.open(BytesIO(data)) as raster:
        if profile == "blur":
            return png(raster.filter(ImageFilter.GaussianBlur(radius=1.7)))
        scaled = raster.resize(tuple(round(edge * .55) for edge in raster.size), Image.Resampling.LANCZOS)
        output = BytesIO()
        scaled.save(output, format="JPEG", quality=35)
        return output.getvalue()


def load(task):
    source, spec = task
    if source == "public":
        root, truth = spec
        data = (root / truth["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != truth["sha256"]:
            raise ValueError(f"Unexpected public bytes for {truth['id']}")
        if data.startswith(b"%PDF-"):
            with pdf_page(data, inspect_text=False) as (raster, _, _):
                data = png(raster)
        return data, dict(truth, profile="public")
    language, layout, scenario, profile = spec
    data, truth = fixture(language, layout, scenario)
    return degrade(data, profile), dict(truth, profile=profile, original_sha256=hashlib.sha256(data).hexdigest())


def page(data, recognizer, folder):
    config = Configuration(**json.loads((ROOT / "reports/session13/ocr.json").read_text()))

    def ocr(raster):
        path = folder / "page-input.png"
        raster.save(path)
        return read(path, config, recognize_page=recognizer)

    return route(data, "ocr", ocr=ocr, inspect_text=False)


def automatic_region(tokens):
    """Select one observed OCR word near one localized invoice-number label."""
    rows = localized_rows(tokens)
    anchors = [(index, match, box) for index, (_, labels) in enumerate(rows) for match, box in labels
               if match.lastgroup == "number" and box[1] < .55 * SIZE[1]]
    if len(anchors) != 1:
        return None
    index, match, anchor = anchors[0]
    spans, labels = rows[index]
    height = max(1, median(token["image_box"][3] - token["image_box"][1] for token in tokens))
    following = horizontal_tokens(spans, labels, match)
    candidates = following[:1] if following and following[0]["image_box"][0] - anchor[2] <= 6 * height else []
    if not candidates:
        below = vertical_token(rows, index, anchor, height)
        candidates = [below] if below is not None else []
    if not candidates:
        return None
    token = candidates[0]
    region = token["image_box"]
    if not any(char.isdigit() for char in token["text"]) or LOCAL_DATE.fullmatch(token["text"]):
        return None
    _, local = localized_number_evidence(tokens)
    competing = competing_number_evidence(tokens) + local
    if any(overlap(region, box) for _, box, _ in competing) or SIZE[0] - region[2] <= RIGHT_MARGIN:
        return None
    return region


def read_crop(raster, region, recognizer, folder, psm):
    bounds = crop_bounds(raster.size, region)
    if bounds is None:
        return None
    path = folder / "value.png"
    date_crop(raster, region).save(path)
    tokens = recognizer(path, psm=psm, dpi=300, timeout=4)["tokens"]
    if len(tokens) != 1:
        return None
    value = tokens[0]["text"]
    if not ID_VALUE.fullmatch(value) or LOCAL_DATE.fullmatch(value) or not any(char.isdigit() for char in value):
        return None
    return confirmation_from_tokens(tokens, {"value": value, "box": region}, bounds, raster.size)


def grounded(candidate, truth):
    return bool(candidate and candidate["value"] == truth["number"] and overlap(candidate["box"], truth["box"]))


def outcome(item, truth):
    if item is None:
        return "correct_blank" if truth["number"] is None else "abstained"
    return "correct" if grounded(item, truth) else "incorrect"


def extract(data, doc):
    with patch("operia.invoice_inference.route", return_value=doc):
        fields = inference(data, mode="ocr", number_label_review=True, number_header_review=True)["fields"]
    number = fields["invoice_number"]
    return {"value": number["value"], "box": number["evidence_box"]} if number["value"] is not None else None


def evaluate(task, tessdata):
    data, truth = load(task)
    generated = truth["number"] is not None
    records = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        recognizers = {
            mode: partial(recognize, language=language, tessdata=tessdata)
            for mode, language in (("eng", "eng"), ("locale", PACKS[truth["language"]]))
        }
        for mode, recognizer in recognizers.items():
            start = perf_counter()
            doc = page(data, recognizer, folder)
            page_ms = (perf_counter() - start) * 1000
            item = extract(data, doc)
            records[mode] = dict(
                exact_read=generated and any(token["text"] == truth["number"] and overlap(token["image_box"], truth["box"])
                                             for token in doc["tokens"]),
                outcome=outcome(item, truth), page_ms=round(page_ms, 2),
                elapsed_ms=round((perf_counter() - start) * 1000, 2),
            )
        region = automatic_region(doc["tokens"]) if item is None else None
        start = perf_counter()
        recovered = None
        if region is not None:
            first = read_crop(doc["raster"], region, recognizers["locale"], folder, 7)
            second = read_crop(doc["raster"], region, recognizers["eng"], folder, 8) if first else None
            if second and first["value"] == second["value"] and overlap(first["box"], second["box"]):
                recovered = first
        crop_ms = round((perf_counter() - start) * 1000, 2)
        records["locale_crop"] = dict(
            exact_read=records["locale"]["exact_read"] or grounded(recovered, truth),
            outcome=outcome(item or recovered, truth), elapsed_ms=round(records["locale"]["elapsed_ms"] + crop_ms, 2),
            attempted=region is not None, crop_ms=crop_ms,
        )
        oracle = {
            mode: grounded(read_crop(doc["raster"], truth["box"], recognizer, folder, 7), truth)
            for mode, recognizer in recognizers.items()
        } if generated else {}
    return dict(
        id=truth["id"], language=truth["language"], layout=truth["layout"], profile=truth["profile"],
        expected_number=generated, sha256=hashlib.sha256(data).hexdigest(),
        original_sha256=truth.get("original_sha256"), oracle=oracle, **records,
    )


def p95(values):
    if not values:
        return None
    return sorted(values)[(95 * len(values) + 99)//100 - 1]


def summarize(rows):
    result = {"documents": len(rows), "expected": sum(row["expected_number"] for row in rows)}
    for mode in MODES:
        decisions = [row[mode] for row in rows]
        result[mode] = dict(
            exact_reads=sum(row["exact_read"] for row in decisions),
            outcomes=dict(Counter(row["outcome"] for row in decisions)),
            elapsed_p95_ms=p95([row["elapsed_ms"] for row in decisions]),
            lost_correct=sum(row["eng"]["outcome"] in ("correct", "correct_blank")
                             and row[mode]["outcome"] not in ("correct", "correct_blank") for row in rows),
            new_incorrect=sum(row[mode]["outcome"] == "incorrect" and row["eng"]["outcome"] != "incorrect" for row in rows),
        )
        if mode != "locale_crop":
            result[mode]["page_p95_ms"] = p95([row["page_ms"] for row in decisions])
    attempts = [row["locale_crop"]["crop_ms"] for row in rows if row["locale_crop"]["attempted"]]
    result["locale_crop"].update(crop_attempts=len(attempts), crop_p95_ms=p95(attempts))
    result["oracle"] = {mode: sum(row["oracle"].get(mode, False) for row in rows) for mode in ("eng", "locale")}
    return result


def run(tessdata, public_root, jobs, validate=False):
    for language, expected in TESSDATA.items():
        path = tessdata / f"{language}.traineddata"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected language model bytes for {language}")
    manifest = json.loads((ROOT / "reports/ml_v4/invoice_number_locale_public.json").read_text())
    synthetic = [("synthetic", (lang, layout, scenario, profile))
                 for lang in LANGUAGES for layout in LAYOUTS for scenario in SCENARIOS for profile in PROFILES]
    public = [("public", (public_root, doc)) for doc in manifest]
    if validate:
        synthetic = synthetic[:2] + synthetic[-2:]
    else:
        expected = len(LANGUAGES) * len(LAYOUTS) * len(SCENARIOS) * len(PROFILES)
        assert len(synthetic) == expected
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        worker = partial(evaluate, tessdata=tessdata)
        rows = list(pool.map(worker, synthetic))
        external = list(pool.map(worker, public))
    if len({row["sha256"] for row in rows + external}) != len(rows + external):
        raise ValueError("Repeated input bytes")
    return dict(
        language_model_revision=MODEL_REVISION, tessdata_sha256=TESSDATA, jobs=jobs,
        synthetic=dict(total=summarize(rows), by_language={
            lang: summarize([row for row in rows if row["language"] == lang]) for lang in LANGUAGES
        }, by_profile={p: summarize([row for row in rows if row["profile"] == p]) for p in PROFILES}, documents=rows),
        public=dict(total=summarize(external), documents=external),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tessdata", type=Path, required=True)
    parser.add_argument("--public-root", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    report = run(args.tessdata.resolve(), args.public_root, args.jobs, validate=args.smoke)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
