"""Compare the number header fallback on disjoint Hyperbots documents."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter

from operia.header_policy_experiment import NUMBER
from operia.invoice_inference import inference
from operia.invoice_io import route
from operia.ml_v4_candidates import agree, build_pool, crop_value
from operia.ml_v4_number_external import FIELD, PROFILES, load_capture
from operia.number_header_reread import read_header_number
from operia.pilot import overlap
from operia.public_invoice_benchmark import located_rows


def evaluate(job, *, header_reader=read_header_number, grounded=overlap):
    directory, fixture, profile, cohort = job
    data, region = load_capture(directory, fixture, profile)
    original = inference(data, mode="ocr", inspect_text=False)
    base_field = original["fields"][FIELD]
    expected = fixture["expected"]
    prior = None
    extra = None
    extra_ms = None
    status = "baseline_answer"
    failure = None
    if base_field["value"] is None:
        document = route(data, mode="ocr", inspect_text=False)
        pools, _, _ = build_pool(original, document, fields=(FIELD,))
        field = pools[FIELD]
        prior = agree(field)
        anchors = [c for c in field["candidates"] if c["source"] != "crop"
                   and c["box"] is not None and c["rule_rejection"] is None]
        status = "page_agreement" if prior else "existing_anchor"
        if not prior and not anchors:
            start = perf_counter()
            extra, status = header_reader(document["raster"])
            extra_ms = (perf_counter()-start)*1000
        if not prior:
            if anchors:
                failure = "anchor_not_corroborated"
            elif not any(NUMBER.search(text) for text, _ in located_rows(document["tokens"])):
                failure = "invoice_label_not_recognized"
            else:
                tokens = [t for t in document["tokens"] if grounded(t["image_box"], region)]
                if not tokens:
                    failure = "no_token_aligned_with_reference"
                elif not any(crop_value(FIELD, t["text"]) == expected for t in tokens):
                    failure = "exact_value_not_recognized_at_reference"
                else:
                    failure = "value_read_but_unassociated"
    elif base_field["value"] != expected or not grounded(base_field["evidence_box"], region):
        failure = "baseline_answer_wrong_or_ungrounded"

    def score(value, box):
        return dict(present=value is not None, correct=value == expected,
                    grounded=value == expected and grounded(box, region),
                    po_confusion=value is not None and value != expected and value == fixture["purchaseOrder"])

    base = (base_field["value"], base_field["evidence_box"])
    agreement = (prior["value"], prior["box"]) if prior else base
    suggestion = (extra["value"], extra["box"]) if extra else agreement
    return dict(id=fixture["id"], cohort=cohort, profile=profile, layout=fixture["layout"],
                has_po=bool(fixture["purchaseOrder"]), baseline=score(*base), agreement=score(*agreement),
                header=score(*suggestion), header_added=extra is not None,
                preserved=suggestion == agreement or agreement[0] is None,
                status=status, prior_failure=failure, header_ms=extra_ms)


def summarize(rows):
    report = dict(documents=len(rows))
    for method in ("baseline", "agreement", "header"):
        report[method] = {key: sum(row[method][key] for row in rows)
                          for key in ("present", "correct", "grounded", "po_confusion")}
    new = [r for r in rows if r["header_added"]]
    latency = [r["header_ms"] for r in rows if r["header_ms"] is not None]
    return dict(report, gains=sum(r["header"]["grounded"] for r in new),
                new_errors=sum(not r["header"]["grounded"] for r in new),
                lost_grounded=sum(r["agreement"]["grounded"] and not r["header"]["grounded"] for r in rows),
                changed_existing=sum(not r["preserved"] for r in rows),
                attempts=len(latency), header_ms_median=median(latency) if latency else None,
                stages=dict(Counter(r["status"] for r in rows)),
                prior_failures=dict(Counter(r["prior_failure"] for r in rows if r["prior_failure"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--reserved", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    dev, reserved = [json.loads((directory / "manifest.json").read_text())
                     for directory in (args.development, args.reserved)]
    if dev["checksum"] != reserved["checksum"] or len(dev["documents"]) != 60 or len(reserved["documents"]) != 40:
        raise ValueError("Unexpected manifests")
    for key in ("id", "sha256"):
        first = {r[key] for r in dev["documents"]}
        second = {r[key] for r in reserved["documents"]}
        if len(first) != 60 or len(second) != 40 or first & second:
            raise ValueError(f"Repeated {key} in Hyperbots cohorts")
    jobs = [(args.development, row, "degraded", "development") for row in dev["documents"]]
    jobs += [(args.reserved, row, profile, "reserved") for row in reserved["documents"] for profile in PROFILES]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        records = list(pool.map(evaluate, jobs))
    summaries = {
        split: {profile: summarize([r for r in records if r["cohort"] == split and r["profile"] == profile])
                for profile in profiles}
        for split, profiles in (("development", ("degraded",)), ("reserved", PROFILES))
    }
    reserved_metrics = summaries["reserved"]
    qualifies = reserved_metrics["degraded"]["gains"] >= 8 and all(
        not (result["new_errors"] or result["changed_existing"]) for result in reserved_metrics.values()
    )
    result = dict(source_sha256=dev["checksum"], summaries=summaries, meets_local_trial_criterion=qualifies,
                  ids={k: [r["id"] for r in m["documents"]] for k, m in (("development", dev), ("reserved", reserved))})
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
