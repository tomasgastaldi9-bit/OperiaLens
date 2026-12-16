"""Reserve 40 annotated FATURA2 invoices outside the earlier document samples."""
import argparse
import hashlib
import json
from collections import defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image

from operia.external_header_benchmark import (
    REVISION, SHA256, TEMPLATE, TRAIN_SHA256, held_out_sample, references, sample, source_file,
)
from operia.ml_v4_cohorts import hashed_name


def materialize(directory, previous, output, *, exclude=()):
    import duckdb

    prior = json.loads(previous.read_text())
    if prior["revision"] != REVISION or prior["parquet_sha256"] != {"train": TRAIN_SHA256, "test": SHA256}:
        raise ValueError("Unexpected previous FATURA2 manifest")
    train = str(source_file(directory, "train"))
    test = str(source_file(directory, "test"))
    output.mkdir(parents=True, exist_ok=True)
    documents = []
    with duckdb.connect() as db:
        test_paths = [row[0] for row in db.execute("SELECT image.path FROM read_parquet(?)", [test]).fetchall()]
        train_paths = [row[0] for row in db.execute("SELECT image.path FROM read_parquet(?)", [train]).fetchall()]
        old_test = sample(test_paths)
        old_train = held_out_sample(train_paths, old_test) + held_out_sample(train_paths, old_test, offset=8)
        old_train += [name for split in prior["splits"].values() for name in split["documents"]]
        newer = [row for path in exclude for row in json.loads(path.read_text())["documents"]]
        excluded = set(old_train) | {row["id"] for row in newer}
        reference_templates = set(prior["splits"]["test"]["templates"])
        groups = defaultdict(list)
        names = db.execute(
            "SELECT image.path FROM read_parquet(?) WHERE list_contains(ner_tags, 12)", [train],
        ).fetchall()
        for (name,) in names:
            template = TEMPLATE.fullmatch(name)[1]
            if template in reference_templates and name not in excluded:
                groups[template].append(name)
        templates = sorted((name for name, group in groups.items() if len(group) >= 8), key=hashed_name)[:5]
        selected = [name for template in templates for name in sorted(groups[template], key=hashed_name)[:8]]
        rows = db.execute(
            "SELECT image.path, image.bytes, tokens, ner_tags, bboxes FROM read_parquet(?) "
            "WHERE image.path IN (SELECT unnest(?))", [train, selected],
        ).fetchall()
        by_name = {row[0]: row for row in rows}
        if len(rows) != 40 or len(by_name) != 40:
            raise ValueError("Expected 40 previously unused annotated images")
        previous_hashes = {
            sha for source, entries in ((train, old_train), (test, old_test))
            for (sha,) in db.execute(
                "SELECT sha256(image.bytes) FROM read_parquet(?) WHERE image.path IN (SELECT unnest(?))",
                [source, entries],
            ).fetchall()
        }
        previous_hashes.update(row["sha256"] for row in newer)
        for name in selected:
            _, data, tokens, tags, boxes = by_name[name]
            words, regions = zip(*[(token, box) for token, tag, box in zip(tokens, tags, boxes, strict=True)
                                   if tag == 12], strict=True)
            with Image.open(BytesIO(data)) as image:
                expected, _ = references(words, [12] * len(words), regions, *image.size)["invoice_number"]
            sha = hashlib.sha256(data).hexdigest()
            if sha in previous_hashes:
                raise ValueError("Repeated FATURA2 image bytes")
            previous_hashes.add(sha)
            (output / name).write_bytes(data)
            documents.append(dict(id=name, file=name, sha256=sha, expected=expected, region=regions[0],
                                  layout=TEMPLATE.fullmatch(name)[1], purchaseOrder=None))
    manifest = dict(revision=REVISION, checksum=TRAIN_SHA256, documents=documents)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fatura", required=True, type=Path)
    parser.add_argument("--previous", default=Path("reports/ml_v4/fatura2_cohorts.json"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--exclude", action="append", default=[], type=Path,
                        help="Exclude IDs and image hashes in a prior FATURA2 capture manifest")
    args = parser.parse_args()
    materialize(args.fatura, args.previous, args.output, exclude=args.exclude)
