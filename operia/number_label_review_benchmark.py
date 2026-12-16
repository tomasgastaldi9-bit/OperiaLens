"""Compare invoice-label review reasons against unseen synthetic photographs."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from operia.invoice_inference import inference
from operia.invoice_io import image_page
from operia.invoice_local_recapture_benchmark import check_reserved
from operia.ledgerlens_number_cohort import REVISION, SHA256
from operia.ml_v4_number_external import load_capture
from operia.number_column_locator import locate_aligned_column_number
from operia.number_edge_photo_benchmark import photo_variants
from operia.number_header_reread import expanded_header
from operia.number_label_review import CHECK_EDGE, LABEL_FOUND
from operia.number_light_ocr_benchmark import recognize_capture
from operia.number_worker_benchmark import summarize_runtime
from operia.pilot import overlap

PROFILES = ("original", "photo-full", "photo-right-51", "photo-right-74")


def evaluate(task):
    directory, fixture = task
    original, region = load_capture(directory, fixture, "rendered")
    results = {}
    with TemporaryDirectory() as folder:
        header = Path(folder) / "header.png"
        for profile, blob, region, clipped in photo_variants(original, fixture["region"], region):
            if profile not in PROFILES:
                continue
            item = inference(blob, mode="ocr", inspect_text=False, number_label_review=True)["fields"]["invoice_number"]
            expected = fixture["expected"]
            blank = item["value"] is None
            reason = item["abstention_reason"]
            row = dict(
                blank=blank, label=reason in (LABEL_FOUND, CHECK_EDGE), edge=reason == CHECK_EDGE,
                clipped=clipped, missing_region=region is None,
                baseline_grounded=item["value"] == expected and region is not None and overlap(item["evidence_box"], region),
                raw_exact=False, recovered=False, wrong_recovery=False, attempt=None,
            )
            if blank:
                start = perf_counter()
                raster = image_page(blob)
                expanded_header(raster).save(header)
                setup = (perf_counter() - start) * 1000
                read = recognize_capture(raster, header, setup, "tesseract-6", None,
                                         eligible=True, fallback=locate_aligned_column_number)
                confirmed = read["confirmed"]
                exact = region is not None and any(t["text"] == expected and overlap(t["box"], region)
                                                   for t in read["tokens"])
                recovered = bool(confirmed and confirmed["value"] == expected and region is not None
                                 and overlap(confirmed["box"], region))
                row.update(raw_exact=exact, recovered=recovered, wrong_recovery=bool(confirmed and not recovered),
                           attempt={key: read[key] for key in ("status", "wall_ms")})
            results[profile] = row
    return results


def summarize(rows):
    return dict(
        captures=len(rows),
        **{name: sum(row[name] for row in rows) for name in (
            "blank", "label", "edge", "clipped", "missing_region", "baseline_grounded",
            "raw_exact", "recovered", "wrong_recovery",
        )},
        label_with_raw_exact=sum(row["label"] and row["raw_exact"] for row in rows),
        recovered_with_label=sum(row["label"] and row["recovered"] for row in rows),
        blank_and_clipped=sum(row["blank"] and row["clipped"] for row in rows),
        edge_and_clipped=sum(row["edge"] and row["clipped"] for row in rows),
        edge_without_clipping=sum(row["edge"] and not row["clipped"] for row in rows),
        runtime=summarize_runtime([row["attempt"] for row in rows if row["attempt"] is not None]),
    )


def run(directory, previous, jobs):
    fixtures = check_reserved(directory, previous)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(evaluate, [(directory, row) for row in fixtures]))
    return dict(
        revision=REVISION, checksum=SHA256,
        documents=[{key: row[key] for key in ("id", "layout", "sha256")} for row in fixtures],
        profiles={profile: summarize([record[profile] for record in records]) for profile in PROFILES},
        total=summarize([row for record in records for row in record.values()]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserved", required=True, type=Path)
    parser.add_argument("--previous", required=True, nargs=5, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    report = run(args.reserved, args.previous, args.jobs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
