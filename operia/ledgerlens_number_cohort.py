"""Materialize a frozen, layout-balanced external invoice cohort."""
import argparse
import hashlib
import json
from pathlib import Path

REVISION = "68380c7fc2c5257b40d4b6f2013f0626b11d45f9"
SHA256 = "7b86f4e4d44bbaace2a43997b46898036a3acf64a42ee267d10745228cd12f21"
URL = (f"https://huggingface.co/datasets/Fawaz0ibra/ledgerlens-synthetic-invoices/resolve/"
       f"{REVISION}/data/test-00000-of-00001.parquet")


def hashed(value):
    return hashlib.sha256(value.encode()).digest()


def materialize(source, output, *, after_diagnostic=False, offset=None):
    import duckdb

    if offset is None:
        offset = 10 if after_diagnostic else 0
    if offset < 0:
        raise ValueError("Cohort offset must be nonnegative")
    with source.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            raise ValueError("LedgerLens Parquet hash mismatch")
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    with duckdb.connect() as database:
        rows = database.execute(
            'SELECT "index", ground_truth FROM read_parquet(?) WHERE anomaly_type IS NULL',
            [str(source)],
        ).fetchall()
        buckets = {(design, has_po): [] for design in ("a", "b") for has_po in (False, True)}
        for index, raw in rows:
            truth = json.loads(raw)
            if truth["anomaly"] is not None or truth["index"] != index:
                raise ValueError("Unexpected LedgerLens annotation")
            buckets[truth["design"], bool(truth["invoice"]["purchase_order_number"])].append((index, truth))
        selected = [item for group in buckets.values()
                    for item in sorted(group, key=lambda row: hashed(str(row[0])))[offset:offset+10]]
        if len(selected) != 40 or len({r[0] for r in selected}) != 40:
            raise ValueError("Expected 40 distinct invoices")
        for index, truth in selected:
            data = database.execute(
                'SELECT image.bytes FROM read_parquet(?) WHERE "index" = ?', [str(source), index]
            ).fetchone()[0]
            layout = {entry["field"]: entry for entry in truth["layout"]["fields"]}
            number = layout["invoice.invoice_number"]
            invoice = truth["invoice"]
            if number["text"] != invoice["invoice_number"]:
                raise ValueError("Invoice reference mismatch")
            po = layout.get("invoice.purchase_order_number")
            if bool(po) != bool(invoice["purchase_order_number"]) or (po and po["text"] != invoice["purchase_order_number"]):
                raise ValueError("Purchase-order reference mismatch")
            key = f"ledgerlens-{index:05}"
            file = f"{key}.png"
            (output / file).write_bytes(data)
            manifest.append(dict(
                id=key, file=file, sha256=hashlib.sha256(data).hexdigest(),
                layout=truth["design"], expected=number["text"], region=number["png"],
                purchaseOrder=po["text"] if po else None, purchase_order_box=po["png"] if po else None,
            ))
    if len({r["sha256"] for r in manifest}) != 40:
        raise ValueError("Repeated images in LedgerLens cohort")
    report = dict(checksum=SHA256, revision=REVISION, url=URL, documents=manifest)
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--after-diagnostic", action="store_true",
                           help="Select the next ten originals per stratum after the diagnostic cohort")
    selection.add_argument("--offset", type=int, help="Skip this many originals per stratum")
    args = parser.parse_args()
    materialize(args.parquet, args.output, after_diagnostic=args.after_diagnostic, offset=args.offset)


if __name__ == "__main__":
    main()
