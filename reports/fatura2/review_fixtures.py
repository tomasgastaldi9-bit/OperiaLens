"""Prepare local browser-test files from pinned FATURA2 and a synthetic control."""
import argparse
import json
from io import BytesIO
from pathlib import Path

from PIL import Image

from operia.external_header_benchmark import references, source_file
from operia.issue_date_benchmark import reserved_document

CASES = {
    "Template14_Instance35.jpg": "agreement",
    "Template26_Instance116.jpg": "agreement",
    "Template36_Instance91.jpg": "agreement",
    "Template47_Instance137.jpg": "agreement",
    "Template14_Instance51.jpg": "disagreement",
    "Template45_Instance153.jpg": "disagreement",
    "Template36_Instance171.jpg": "disagreement",
}


def main():
    import duckdb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("private/fatura2"))
    parser.add_argument("--output", type=Path, default=Path("private/date-review"))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as database:
        rows = database.execute(
            "SELECT image.path, image.bytes, tokens, ner_tags, bboxes "
            "FROM read_parquet(?) WHERE image.path IN (SELECT unnest(?)) ORDER BY image.path",
            [str(source_file(args.data, "train")), list(CASES)],
        ).fetchall()
    if {row[0] for row in rows} != set(CASES) or len(rows) != len(CASES):
        raise ValueError("Unexpected FATURA2 review fixtures")
    manifest = []
    for name, content, tokens, tags, boxes in rows:
        with Image.open(BytesIO(content)) as image:
            expected, region = references(tokens, tags, boxes, *image.size)["date"]
        if expected is None or region is None:
            raise ValueError(f"Missing date annotation in {name}")
        (args.output / name).write_bytes(content)
        manifest.append(dict(file=name, case=CASES[name], expected=expected, region=region))
    pdf, (expected, region) = reserved_document("ambiguous_issue", 0)
    name = "ambiguous_issue.pdf"
    (args.output / name).write_bytes(pdf)
    manifest.append(dict(file=name, case="ambiguous", expected=expected, region=region))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
