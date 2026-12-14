"""Compare frozen header policies on a template-balanced FATURA2 sample."""
import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from PIL import Image

from operia.date_reread import confirmed_date
from operia.extraction import normalize
from operia.header_policy_experiment import supplemental_headers
from operia.invoice_inference import inference
from operia.invoice_io import canonical_box, route
from operia.issue_date_benchmark import ISSUE, date_roles, select_issue_date
from operia.public_invoice_benchmark import header_evidence, located_rows

REPO = "https://huggingface.co/datasets/mathieu1256/FATURA2-invoices"
REVISION = "bcbb2fbb3c4701b87f5659ecbfbc55ad695aac21"
SHA256 = "eb94671386e613fb812ef7e146b8eec0cef7ea3e14c1b2d041f84d59f30a4954"
URL = f"{REPO}/resolve/{REVISION}/data/test-00000-of-00001.parquet"
TRAIN_SHA256 = "26672c2216cbb9821b391798301bceeeaa3cc570d5ebb1f195f98e602647cd83"
TRAIN_URL = f"{REPO}/resolve/{REVISION}/data/train-00000-of-00001.parquet"
TEMPLATE = re.compile(r"(Template[0-9]+)_Instance[0-9]+\.jpg")
LABELS = {
    "invoice_number": (12, re.compile(r"(?:invoice (?:id|#|number))\s+([^\s]+)", re.I)),
    "date": (3, re.compile(r"(?:invoice )?date\s+(\d{2}-[A-Za-z]{3}-\d{4})", re.I)),
    "due_date": (4, re.compile(r"due date\s+(\d{2}-[A-Za-z]{3}-\d{4})", re.I)),
}
FIELDS = ("invoice_number", "date")


def source_file(directory, partition="test"):
    file = directory / f"{partition}.parquet"
    url, checksum = (URL, SHA256) if partition == "test" else (TRAIN_URL, TRAIN_SHA256)
    if not file.exists():
        with TemporaryDirectory(dir=directory) as temp, urlopen(url, timeout=90) as response:
            pending = Path(temp) / file.name
            pending.write_bytes(response.read())
            if hashlib.sha256(pending.read_bytes()).hexdigest() != checksum:
                raise ValueError("FATURA2 download hash mismatch")
            pending.replace(file)
    if hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
        raise ValueError("FATURA2 cache hash mismatch")
    return file


def sample(paths):
    groups = defaultdict(list)
    for name in paths:
        match = TEMPLATE.fullmatch(name)
        if match is None:
            raise ValueError(f"Unexpected FATURA2 image path: {name}")
        groups[match[1]].append(name)
    if len(set(paths)) != len(paths) or len(groups) != 7 or any(len(names) != 200 for names in groups.values()):
        raise ValueError("Unexpected FATURA2 partition structure")
    return [name for _, names in sorted(groups.items())
            for name in sorted(names, key=lambda s: hashlib.sha256(s.encode()).digest())[:6]]


def held_out_sample(paths, development, *, offset=0):
    development_templates = {TEMPLATE.fullmatch(name)[1] for name in development}
    groups = defaultdict(list)
    for name in paths:
        match = TEMPLATE.fullmatch(name)
        if match is None:
            raise ValueError(f"Unexpected FATURA2 path: {name}")
        if match[1] not in development_templates:
            groups[match[1]].append(name)
    if len(set(paths)) != len(paths) or len(groups) != 43 or any(len(names) != 200 for names in groups.values()):
        raise ValueError("Unexpected template composition in FATURA2 train partition")
    selected = sorted(groups, key=lambda s: hashlib.sha256(s.encode()).digest())[offset:offset+8]
    return [name for key in selected
            for name in sorted(groups[key], key=lambda s: hashlib.sha256(s.encode()).digest())[:6]]


def references(tokens, tags, boxes, width, height):
    output = {}
    for field, (class_id, pattern) in LABELS.items():
        elements = [(token, tuple(box)) for token, tag, box in zip(tokens, tags, boxes, strict=True)
                    if tag == class_id]
        if not elements:
            output[field] = (None, None)
            continue
        text = " ".join(token for token, _ in elements)
        match = pattern.fullmatch(text)
        regions = {box for _, box in elements}
        if match is None or len(regions) != 1:
            raise ValueError(f"Unexpected field annotation for {field}")
        box = canonical_box(regions.pop(), width, height)
        if field == "invoice_number":
            value = normalize(field, match[1])
        else:
            value = datetime.strptime(match[1], "%d-%b-%Y").date().isoformat()
        if value is None or box is None:
            raise ValueError(f"Invalid field annotation for {field}")
        output[field] = (value, box)
    return output


def inside_region(predicted, region):
    """FATURA2 labels full rows, so grade coverage of the prediction by its row."""
    if predicted is None or region is None:
        return False
    a, b, c, d = predicted
    x, y, w, z = region
    area = (c-a) * (d-b)
    intersection = max(0, min(c,w)-max(a,x)) * max(0, min(d,z)-max(b,y))
    return area > 0 and intersection / area >= .8


def reference_observed(field, expected, region, tokens):
    if expected is None:
        return False
    literal = (datetime.fromisoformat(expected).strftime("%d-%b-%Y") if field == "date" else expected)
    pattern = re.compile(rf"(?<!\w){re.escape(literal)}(?!\w)", re.I)
    regional = [token for token in tokens if inside_region(token["image_box"], region)]
    return any(pattern.search(line) for line, _ in located_rows(regional))


def compare_headers(output, tokens):
    baselines = {f: (output["fields"][f]["value"], output["fields"][f]["evidence_box"]) for f in FIELDS}
    number_policy = baselines["invoice_number"]
    if number_policy[0] is None:
        number_policy = header_evidence(tokens).get("invoice_number", number_policy)
    roles = list(date_roles(tokens))
    revised = dict(invoice_number=number_policy, date=select_issue_date(baselines["date"], roles))
    return baselines, revised, supplemental_headers(tokens, baselines)


def evaluate(row, *, reread=False):
    name, image, tokens, tags, boxes = row
    with Image.open(BytesIO(image)) as bitmap:
        ref = references(tokens, tags, boxes, *bitmap.size)
    options = dict(mode="ocr", inspect_text=False)
    output = inference(image, model="logistic", **options)
    doc = route(image, **options)
    if output["route"] != doc["engine"] or output["route"] != "tesseract":
        raise RuntimeError(f"Unexpected OCR route for {name}")
    baselines, revised, adapted = compare_headers(output, doc["tokens"])
    roles = list(date_roles(doc["tokens"]))
    record = dict(name=name, template=TEMPLATE.fullmatch(name)[1], sha256=hashlib.sha256(image).hexdigest(),
                has_due_date=ref["due_date"][0] is not None,
                explicit_issue_rows=sum(r["label"] in ISSUE for r in roles),
                fields={field: dict(
                    expected=ref[field], base=baselines[field], policy=revised[field], adapted=adapted[field],
                    reference_observed=reference_observed(field, *ref[field], doc["tokens"]),
                    reference_candidate=ref[field][0] is not None and any(
                        c["field"] == field and c["value"] == ref[field][0]
                        and inside_region(c["box"], ref[field][1]) for c in output["candidates"]
                    ),
                ) for field in FIELDS})
    if reread:
        confirmed, second = confirmed_date(baselines["date"], adapted["date"], doc["raster"])
        record["fields"]["date"].update(confirmed=confirmed, second_read=second)
    return record


def summarize(results):
    output = {field: Counter() for field in FIELDS}
    for row in results:
        for field, item in row["fields"].items():
            expected, region = item["expected"]
            base = item["base"]
            scores = output[field]
            scores["annotated"] += expected is not None
            scores["reference_observed"] += item.get("reference_observed", False)
            scores["reference_candidate"] += item.get("reference_candidate", False)
            names = [name for name in ("base", "policy", "adapted", "confirmed") if name in item]
            for name in names:
                value, box = item[name]
                correct = expected is not None and value == expected
                scores[f"{name}_correct"] += correct
                scores[f"{name}_localized"] += correct and inside_region(box, region)
                scores[f"{name}_wrong"] += expected is not None and value is not None and value != expected
                scores[f"{name}_abstentions"] += expected is not None and value is None
                scores[f"{name}_unannotated_predictions"] += expected is None and value is not None
                if name != "base":
                    prefix = "" if name == "policy" else f"{name}_"
                    scores[prefix + "changed"] += base != item[name]
                    scores[prefix + "correct_gained"] += correct and base[0] != expected
                    scores[prefix + "correct_lost"] += expected is not None and base[0] == expected and not correct
                    scores[prefix + "new_wrong"] += expected is not None and base[0] != value and value is not None and not correct
    return output


def main():
    import duckdb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("private/fatura2"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--partition", choices=("test", "train"), default="test")
    parser.add_argument("--reread", action="store_true")
    parser.add_argument("--fresh-templates", action="store_true", help="Use the next eight train templates")
    args = parser.parse_args()
    if args.fresh_templates and args.partition != "train":
        parser.error("--fresh-templates requires --partition train")
    args.directory.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        development = str(source_file(args.directory))
        names = sample([row[0] for row in db.execute("SELECT image.path FROM read_parquet(?)", [development]).fetchall()])
        file = str(source_file(args.directory, args.partition))
        if args.partition == "train":
            available = [row[0] for row in db.execute("SELECT image.path FROM read_parquet(?)", [file]).fetchall()]
            names = held_out_sample(available, names, offset=8 if args.fresh_templates else 0)
        rows = db.execute(
            "SELECT image.path, image.bytes, tokens, ner_tags, bboxes "
            "FROM read_parquet(?) WHERE image.path IN (SELECT unnest(?)) ORDER BY image.path",
            [file, names],
        ).fetchall()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(partial(evaluate, reread=args.reread), rows))
    report = dict(revision=REVISION, partition=args.partition,
                  parquet_sha256=SHA256 if args.partition == "test" else TRAIN_SHA256,
                  model="logistic", documents=len(results),
                  tesseract=subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0],
                  duckdb=duckdb.__version__, documents_with_due_date=sum(r["has_due_date"] for r in results),
                  overall=summarize(results),
                  by_template={key: summarize([r for r in results if r["template"] == key])
                               for key in sorted({r["template"] for r in results})},
                  sample=[{k: r[k] for k in ("name", "sha256", "has_due_date", "explicit_issue_rows")} for r in results])
    suffix = "" if args.partition == "test" else "-held-out"
    suffix += "-fresh" if args.fresh_templates else ""
    suffix += "-reread" if args.reread else ""
    (args.directory / f"metrics{suffix}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.directory / f"predictions{suffix}.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
