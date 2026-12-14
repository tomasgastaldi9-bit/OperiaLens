"""Prepare blind review lots and score the two pilot CSVs locally."""
import argparse
import csv
import json
from io import BytesIO
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from PIL import Image

from operia.external_header_benchmark import references, source_file
from operia.issue_date_benchmark import reserved_document

# Pair by previous response behavior. Each lot has two agreements, two difficult
# cases and two ambiguous controls, presented in mixed order.
LOTS = {
    "A": ("Template14_Instance35.jpg", "Template14_Instance51.jpg", 0,
          "Template47_Instance137.jpg", "Template36_Instance171.jpg", 1),
    "B": ("Template26_Instance116.jpg", "Template45_Instance153.jpg", 2,
          "Template36_Instance91.jpg", "Template47_Instance104.jpg", 3),
}


def prepare(data, output):
    import duckdb

    data.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    names = [x for lot in LOTS.values() for x in lot if isinstance(x, str)]
    with duckdb.connect() as db:
        rows = db.execute(
            "SELECT image.path, image.bytes, tokens, ner_tags, bboxes FROM read_parquet(?) "
            "WHERE image.path IN (SELECT unnest(?))",
            [str(source_file(data, "train")), names],
        ).fetchall()
    documents = {}
    for name, content, tokens, tags, boxes in rows:
        with Image.open(BytesIO(content)) as image:
            truth, _ = references(tokens, tags, boxes, *image.size)["date"]
        if truth is None:
            raise ValueError(f"No issue date annotated for {name}")
        documents[name] = content, truth
    reference = {}
    with ZipFile(output / "lotes-fecha.zip", "w") as archive:
        for lot, sources in LOTS.items():
            for i, source in enumerate(sources, 1):
                case = f"{lot}{i:02}"
                if isinstance(source, str):
                    content, truth = documents[source]
                    extension = "jpg"
                else:
                    content, (truth, _) = reserved_document("ambiguous_issue", source)
                    extension = "pdf"
                archive.writestr(f"Lote-{lot}/{case}.{extension}", content)
                reference[case] = truth
    (output / "references.json").write_text(json.dumps(reference, indent=2) + "\n")


def score(paths, references):
    groups = {}
    seen = set()
    with references.open() as source:
        expected = json.load(source)
    for path in paths:
        with path.open(newline="") as source:
            rows = list(csv.DictReader(source))
        if len(rows) != 6:
            raise ValueError(f"Expected six reviewed cases in {path}")
        mode = rows[0]["mode"]
        if mode not in {"off", "on"} or mode in groups:
            raise ValueError("Expected one CSV per configuration")
        lot = {row["case_id"][0] for row in rows if row["case_id"] in expected}
        if len(lot) != 1:
            raise ValueError("Each configuration must use a single lot")
        for row in rows:
            case = row["case_id"]
            if case not in expected or case in seen or row["mode"] != mode:
                raise ValueError(f"Unexpected or repeated case: {case}")
            seen.add(case)
            n = [int(row[k]) for k in ("extraction_ms", "review_ms", "total_ms")]
            if min(n) < 0 or n[0] + n[1] != n[2] or any(row[k] not in {"0", "1"} for k in ("edited", "suggested")):
                raise ValueError(f"Invalid measurement for {case}")
        groups[mode] = dict(
            documents=len(rows),
            suggestions=sum(int(row["suggested"]) for row in rows),
            entries_or_corrections=sum(int(row["edited"]) for row in rows),
            errors=sum((row["exported_date"] or None) != expected[row["case_id"]] for row in rows),
            **{f"median_{k}": median(int(row[k]) for row in rows) for k in ("extraction_ms", "review_ms", "total_ms")},
        )
    if seen != expected.keys():
        raise ValueError("Both complete lots are required")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("private/fatura2"))
    parser.add_argument("--output", type=Path, default=Path("private/date-pilot"))
    parser.add_argument("--score", nargs=2, type=Path, metavar=("OFF", "ON"))
    args = parser.parse_args()
    if args.score:
        print(json.dumps(score(args.score, args.output / "references.json"), indent=2))
    else:
        prepare(args.data, args.output)


if __name__ == "__main__":
    main()
