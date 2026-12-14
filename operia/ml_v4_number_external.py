"""Evaluate frozen invoice-number agreement on rendered Hyperbots invoices."""
import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from statistics import median

from PIL import Image

from operia.invoice_inference import inference
from operia.invoice_io import canonical_box, route
from operia.ml_v4_candidates import agree, build_pool
from operia.pilot import overlap

FIELD = "invoice_number"
PROFILES = ("rendered", "degraded")


def load_capture(directory, fixture, profile):
    original = (directory / fixture["file"]).read_bytes()
    if hashlib.sha256(original).hexdigest() != fixture["sha256"]:
        raise ValueError(f"Raster changed for {fixture['id']}")
    with Image.open(BytesIO(original)) as image:
        region = canonical_box(fixture["region"], *image.size)
        if profile == "rendered":
            data = original
        else:
            size = tuple(round(x * .55) for x in image.size)
            resized = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
            with BytesIO() as buffer:
                resized.save(buffer, format="JPEG", quality=35)
                data = buffer.getvalue()
    return data, region


def evaluate(job):
    directory, fixture, profile = job
    data, region = load_capture(directory, fixture, profile)
    baseline = inference(data, mode="ocr", inspect_text=False)
    base_field = baseline["fields"][FIELD]
    candidate = None
    crop_ms = None
    if base_field["value"] is None:
        document = route(data, mode="ocr", inspect_text=False)
        pools, errors, elapsed = build_pool(baseline, document, fields=(FIELD,))
        field = pools[FIELD]
        candidate = agree(field)
        if errors.get("ocr_failed") or errors.get("invalid_value") or any(
            c["source"] == "crop" for c in field["candidates"]
        ):
            crop_ms = elapsed

    expected = fixture["expected"]
    suggestion = candidate["value"] if candidate else None
    ground = suggestion == expected and overlap(candidate["box"], region) if candidate else False
    return {
        "id": fixture["id"], "profile": profile, "layout": fixture["layout"],
        "has_po": bool(fixture["purchaseOrder"]), "leading_zero": fixture["leadingZero"],
        "base_output": base_field["value"] is not None,
        "base_value_correct": base_field["value"] == expected,
        "base_grounded": base_field["value"] == expected and overlap(base_field["evidence_box"], region),
        "new_output": candidate is not None, "new_grounded": ground,
        "new_wrong_value": candidate is not None and suggestion != expected,
        "new_wrong_box": candidate is not None and suggestion == expected and not ground,
        "new_equals_po": candidate is not None and suggestion != expected and suggestion == fixture["purchaseOrder"],
        "baseline_ms": baseline["primary_latency_ms"], "crop_ms_if_attempted": crop_ms,
    }


def summarize(rows):
    counts = Counter(documents=len(rows))
    for row in rows:
        for key, value in row.items():
            if isinstance(value, bool):
                counts[key] += value
    times = [row["crop_ms_if_attempted"] for row in rows if row["crop_ms_if_attempted"] is not None]
    return dict(counts, baseline_ms_median=median(r["baseline_ms"] for r in rows),
                crop_attempted=len(times), crop_ms_median=median(times) if times else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads((args.directory / "manifest.json").read_text())
    if len(manifest["documents"]) != 60 or len({r["id"] for r in manifest["documents"]}) != 60:
        raise ValueError("Expected 60 distinct fixtures")
    jobs = [(args.directory, fixture, profile) for fixture in manifest["documents"] for profile in PROFILES]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records = list(pool.map(evaluate, jobs))
    profiles = {profile: [r for r in records if r["profile"] == profile] for profile in PROFILES}
    unique_gains = len({r["id"] for r in records if r["new_grounded"]})
    failures = sum(r["new_wrong_value"] or r["new_wrong_box"] for r in records)
    result = dict(
        source_sha256=manifest["checksum"], chromium=manifest["chromium"],
        distinct_invoices=60, distinct_grounded_gains=unique_gains, new_errors=failures,
        meets_local_trial_criterion=unique_gains >= 10 and failures == 0,
        by_profile={name: summarize(rows) for name, rows in profiles.items()},
        with_purchase_order=summarize([r for r in records if r["has_po"]]),
        with_leading_zero=summarize([r for r in records if r["leading_zero"]]),
        records=records,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
