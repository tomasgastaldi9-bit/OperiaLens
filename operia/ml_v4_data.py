"""Generate version-four candidate data from FATURA2 document cohorts."""
import argparse
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from itertools import permutations
from pathlib import Path

from PIL import Image

from operia.external_header_benchmark import TEMPLATE, inside_region, references, source_file
from operia.invoice_inference import inference
from operia.invoice_io import route
from operia.ml_v4_candidates import build_pool
from operia.pilot import overlap


def label_field(field, truth, boxes, grounded):
    field["truth"] = truth
    field["truth_boxes"] = boxes
    field["baseline_grounded"] = (
        truth is not None and field["baseline"] == truth
        and any(grounded(field["baseline_box"], box) for box in boxes)
    )
    for item in field["candidates"]:
        item["correct"] = (
            truth is not None and item["value"] == truth
            and any(grounded(item["box"], box) for box in boxes)
        )


def extract_record(name, template, source, data, reference, grounded):
    options = dict(mode="ocr", inspect_text=False)
    original = inference(data, **options)
    document = route(data, **options)
    fields, errors, crop_ms = build_pool(original, document, fields=tuple(reference))
    for field, (truth, boxes) in reference.items():
        label_field(fields[field], truth, boxes, grounded)
    return dict(
        id=name, template=template, image_sha256=hashlib.sha256(data).hexdigest(),
        source=source, fields=fields, crop_errors=errors,
        baseline_ms=original["primary_latency_ms"], crop_ms=crop_ms,
    )


def fatura_record(row):
    name, data, tokens, tags, boxes = row
    with Image.open(BytesIO(data)) as bitmap:
        truth, region = references(tokens, tags, boxes, *bitmap.size)["invoice_number"]
    reference = {"invoice_number": (truth, [region] if region else [])}
    return extract_record(name, TEMPLATE.fullmatch(name)[1], "fatura2", data, reference, inside_region)


def synthetic_specs(split):
    from operia.pilot import SPLITS

    generator_split = "validation" if split == "calibration" else split
    position = ("train", "calibration", "test").index(split)
    for family in SPLITS[generator_split]:
        for slot in range(3):
            original = 40_000 + 10 * family + slot
            for profile in ("clean", "jpeg_low_resolution"):
                yield ("v3", family, original, generator_split, profile)
    for order in range(2 * position, 2 * position + 2):
        for slot in range(6):
            yield ("table", order, 200 + 10 * order + slot, generator_split, "clean")


def synthetic_record(spec):
    from operia.audit_dataset import degrade_v2
    from operia.dataset import transform
    from operia.invoice_layout_benchmark import Layout, fixture
    from operia.ml_v4_candidates import FIELDS
    from operia.scale_dataset import render

    kind, template, index, split, profile = spec
    if kind == "table":
        orders = tuple(permutations(("subtotal", "tax", "total")))
        adjustment = ("", "discount", "retention")[index % 3]
        data, values = fixture(Layout(columns=orders[template], adjustment=adjustment), index)
        reference = {field: (values[field][0], [values[field][1]]) for field in FIELDS}
    else:
        image, values, _, evidence, _, _ = render(index, template, split)
        pixels, matrix = degrade_v2(image, profile, index)
        evidence = transform(evidence, matrix)
        buffer = BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        data = buffer.getvalue()
        reference = {
            field: (values[field], [entry["box"] for entry in evidence if entry["field"] == field])
            for field in FIELDS
        }
    return extract_record(f"{kind}:{index}:{profile}", f"{kind}:{template}", kind, data, reference, overlap)


def fatura_rows(directory, manifest, split):
    import duckdb

    source = source_file(directory, "train")
    names = manifest["splits"][split]["documents"]
    with duckdb.connect() as database:
        rows = database.execute(
            "SELECT image.path, image.bytes, tokens, ner_tags, bboxes FROM read_parquet(?) "
            "WHERE image.path IN (SELECT unnest(?))", [str(source), names]
        ).fetchall()
    by_name = {row[0]: row for row in rows}
    if len(rows) != len(names):
        raise ValueError("Document list does not match FATURA2 manifest")
    joined = "\n".join(hashlib.sha256(by_name[name][1]).hexdigest() for name in names)
    if hashlib.sha256(joined.encode("ascii")).hexdigest() != manifest["image_set_sha256"][split]:
        raise ValueError("Document hashes do not match FATURA2 manifest")
    return [by_name[name] for name in names]


def summarize_number(records):
    counts = Counter(documents=len(records))
    for row in records:
        field = row["fields"]["invoice_number"]
        if field["truth"] is None:
            counts["unannotated"] += 1
            continue
        counts["annotated"] += 1
        counts["baseline_grounded"] += field["baseline_grounded"]
        page = [c for c in field["candidates"] if c["source"] != "crop"]
        crops = [c for c in field["candidates"] if c["source"] == "crop"]
        counts["with_localized_value"] += bool(crops)
        counts["page_reachable"] += any(c["correct"] for c in page)
        counts["union_reachable"] += any(c["correct"] for c in page + crops)
        counts["crop_candidates"] += len(crops)
        counts["crop_candidates_grounded"] += sum(c["correct"] for c in crops)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("private/fatura2"))
    parser.add_argument("--manifest", type=Path, default=Path("reports/ml_v4/fatura2_cohorts.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "calibration", "test"), required=True)
    parser.add_argument("--source", choices=("fatura2", "synthetic"), default="fatura2")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.source == "fatura2":
        rows = fatura_rows(args.directory, json.loads(args.manifest.read_text()), args.split)
        evaluate = fatura_record
    else:
        rows = list(synthetic_specs(args.split))
        evaluate = synthetic_record
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records = list(pool.map(evaluate, rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8") as file:
        json.dump(records, file)
    print(json.dumps(summarize_number(records), indent=2))


if __name__ == "__main__":
    main()
