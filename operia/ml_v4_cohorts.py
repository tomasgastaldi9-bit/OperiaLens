"""Fix the FATURA2 ML V4 cohorts before extracting any evaluation examples."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from operia.external_header_benchmark import (
    REVISION,
    SHA256,
    TEMPLATE,
    TRAIN_SHA256,
    held_out_sample,
    sample,
    source_file,
)

TEMPLATE_COUNTS = {"train": 10, "calibration": 8, "test": 9}
DOCUMENTS_PER_TEMPLATE = 16


def hashed_name(name):
    return hashlib.sha256(name.encode("utf-8")).digest()


def cohorts(train_paths, test_paths):
    old_test = sample(test_paths)
    previously_used = old_test + held_out_sample(train_paths, old_test) + held_out_sample(
        train_paths, old_test, offset=8
    )
    excluded = sorted({TEMPLATE.fullmatch(path)[1] for path in previously_used})
    by_template = defaultdict(list)
    for path in train_paths:
        template = TEMPLATE.fullmatch(path)[1]
        if template not in excluded:
            by_template[template].append(path)
    templates = sorted(by_template, key=hashed_name)
    if len(templates) != sum(TEMPLATE_COUNTS.values()):
        raise ValueError("Unexpected number of untouched FATURA2 templates")
    splits = {}
    start = 0
    for split, count in TEMPLATE_COUNTS.items():
        names = sorted(templates[start:start + count])
        start += count
        splits[split] = {
            "templates": names,
            "documents": [
                path
                for template in names
                for path in sorted(by_template[template], key=hashed_name)[:DOCUMENTS_PER_TEMPLATE]
            ],
        }
    return {
        "revision": REVISION,
        "parquet_sha256": {"train": TRAIN_SHA256, "test": SHA256},
        "excluded_templates": excluded,
        "splits": splits,
    }


def main():
    import duckdb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("private/fatura2"))
    parser.add_argument("--output", type=Path, default=Path("private/ml-v4-cohorts.json"))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    with duckdb.connect() as database:
        for split in ("train", "test"):
            file = source_file(args.directory, split)
            paths[split] = [
                row[0] for row in database.execute(
                    "SELECT image.path FROM read_parquet(?)", [str(file)]
                ).fetchall()
            ]
        manifest = cohorts(paths["train"], paths["test"])
        names = [name for split in manifest["splits"].values() for name in split["documents"]]
        file = args.directory / "train.parquet"
        hashes = dict(database.execute(
            "SELECT image.path, sha256(image.bytes) FROM read_parquet(?) "
            "WHERE image.path IN (SELECT unnest(?))", [str(file), names]
        ).fetchall())
    if len(names) != len(hashes) or len(set(hashes.values())) != len(names):
        raise ValueError("Missing or repeated image in the evaluation cohorts")
    manifest["image_set_sha256"] = {
        split: hashlib.sha256(
            "\n".join(hashes[name] for name in entries["documents"]).encode("ascii")
        ).hexdigest()
        for split, entries in manifest["splits"].items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
