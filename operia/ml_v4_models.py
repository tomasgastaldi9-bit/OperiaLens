"""Fit and evaluate candidate selection and abstention for ML V4."""
import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from xgboost import XGBClassifier, XGBRanker

from operia.dataset import SIZE
from operia.ml_v4_candidates import FIELDS
from operia.pilot import overlap


def slots(records):
    for record in records:
        for field, item in record["fields"].items():
            # FATURA2 may omit annotations. The authored generator explicitly labels absent fields.
            if item["truth"] is not None or record["source"] != "fatura2":
                yield field, item


def features(field, candidate, pool):
    value = candidate["value"]
    box = candidate["box"]
    source = candidate["source"]
    corroborated = any(
        other["source"] != source and other["value"] == value
        and overlap(box, other["box"]) for other in pool if other["box"] is not None
    ) if box is not None else False
    x0, y0, x1, y1 = box or (0, 0, 0, 0)
    return dict(
        field=field, source=source, confidence=(candidate["confidence"] or 0) / 100,
        has_confidence=candidate["confidence"] is not None,
        label_edits=candidate["label_edits"] if candidate["label_edits"] is not None else 4,
        accepted_by_rule=candidate["rule_rejection"] is None, corroborated=corroborated,
        length=len(value), digits=sum(c.isdigit() for c in value),
        separators=sum(c in "-/" for c in value), anchor_agreement=candidate.get("anchor_value") == value,
        x=x0 / SIZE[0], y=y0 / SIZE[1], width=(x1-x0) / SIZE[0], height=(y1-y0) / SIZE[1],
    )


def pool_for(item):
    # Require evidence for every selected value and use the same pool for all models.
    return [c for c in item["candidates"] if c["box"] is not None]


def training_rows(records):
    rows, labels, groups = [], [], []
    for field, item in slots(records):
        pool = pool_for(item)
        if pool:
            rows.extend(features(field, candidate, pool) for candidate in pool)
            labels.extend(int(candidate["correct"]) for candidate in pool)
            groups.append(len(pool))
    return rows, labels, groups


def fit_models(records):
    rows, labels, groups = training_rows(records)
    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform(rows)
    tree = dict(n_estimators=100, max_depth=3, learning_rate=.08, n_jobs=2, random_state=42)
    models = {
        "logistic": LogisticRegression(max_iter=1000, random_state=42).fit(matrix, labels),
        "xgboost": XGBClassifier(**tree).fit(matrix, labels),
        "ranker": XGBRanker(objective="rank:pairwise", **tree).fit(matrix, labels, group=groups),
    }
    return vectorizer, models


def predictions(records, vectorizer, model, name):
    slots_list = list(slots(records))
    pools = [pool_for(item) if item["baseline"] is None else [] for _, item in slots_list]
    rows = [features(field, candidate, pool)
            for (field, _), pool in zip(slots_list, pools, strict=True) for candidate in pool]
    if rows:
        matrix = vectorizer.transform(rows)
        values = model.predict(matrix) if name == "ranker" else model.predict_proba(matrix)[:, 1]
    else:
        values = []
    offset = 0
    for (field, item), pool in zip(slots_list, pools, strict=True):
        if pool:
            scores = values[offset:offset+len(pool)]
            best = int(np.argmax(scores))
            yield field, item, pool[best], float(scores[best])
        else:
            yield field, item, None, None
        offset += len(pool)


def calibration_examples(outputs):
    return [
        (dict(field=field, score=score), int(candidate["correct"]))
        for field, _, candidate, score in outputs if candidate is not None
    ]


def calibrated(outputs, transformer, model):
    examples = calibration_examples(outputs)
    if not examples:
        return []
    matrix = transformer.transform([features for features, _ in examples])
    return model.predict_proba(matrix)[:, 1].tolist()


def fit_policy(fit_output, threshold_output):
    examples = calibration_examples(fit_output)
    rows, labels = zip(*examples, strict=True)
    transformer = DictVectorizer(sparse=False)
    calibrator = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    calibrator.fit(transformer.fit_transform(rows), labels)
    probabilities = iter(calibrated(threshold_output, transformer, calibrator))
    groups = defaultdict(list)
    for field, _, candidate, _ in threshold_output:
        if candidate is not None:
            groups[field].append((next(probabilities), candidate["correct"]))
    thresholds = {}
    for field in FIELDS:
        examples = groups[field]
        threshold = None
        for trial in sorted({probability for probability, _ in examples}):
            accepted = [correct for probability, correct in examples if probability >= trial]
            if len(accepted) >= 8 and sum(accepted) / len(accepted) >= .90:
                threshold = trial
                break
        thresholds[field] = threshold
    return transformer, calibrator, thresholds


def partition_calibration(records):
    groups = defaultdict(set)
    for record in records:
        groups[record["source"]].add(record["template"])
    fit = {
        (source, template) for source, templates in groups.items()
        for template in sorted(templates, key=lambda value: hashlib.sha256(value.encode()).digest())[
            :len(templates)//2
        ]
    }
    return (
        [r for r in records if (r["source"], r["template"]) in fit],
        [r for r in records if (r["source"], r["template"]) not in fit],
    )


def evaluate(selected):
    counts = {field: Counter() for field in FIELDS}
    for field, item, candidate in selected:
        value = item["baseline"] if candidate is None else candidate["value"]
        correct = value is not None and value == item["truth"]
        grounded = item["baseline_grounded"] if candidate is None else candidate["correct"]
        counts[field].update(
            slots=1, present=item["truth"] is not None, answered=value is not None,
            correct=correct, grounded=grounded, new_wrong=candidate is not None and not correct,
            new_ungrounded=candidate is not None and not grounded,
            lost_correct=item["baseline_grounded"] and not grounded,
            wrong=value is not None and not correct, null_errors=item["truth"] is None and value is not None,
        )
    return {
        field: dict(c, coverage=c["answered"]/max(1, c["slots"]),
                    evidence_precision=c["grounded"]/max(1, c["answered"]),
                    evidence_recall=c["grounded"]/max(1, c["present"]))
        for field, c in counts.items()
    }


def reliability(labels, probabilities):
    bins = [[] for _ in range(5)]
    for label, probability in zip(labels, probabilities, strict=True):
        bins[min(int(probability * 5), 4)].append((label, probability))
    return [
        dict(count=len(items), observed=sum(y for y, _ in items)/len(items),
             predicted=sum(p for _, p in items)/len(items))
        if items else dict(count=0, observed=None, predicted=None)
        for items in bins
    ]


def agree(item):
    pool = pool_for(item)
    supported = [
        candidate for candidate in pool
        if candidate["source"] == "crop" and candidate["value"] == candidate["anchor_value"]
    ]
    return supported[0] if len({c["value"] for c in supported}) == 1 else None


def read(paths):
    records = []
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            records.extend(json.load(file))
    return records


def audit_splits(*splits):
    templates, hashes, identities = set(), set(), set()
    for records in splits:
        group = {(r["source"], r["template"]) for r in records}
        digests = {r["image_sha256"] for r in records}
        originals = {":".join(r["id"].split(":")[:2]) for r in records}
        if templates & group or hashes & digests or identities & originals:
            raise ValueError("Overlapping templates, original documents or image bytes")
        templates.update(group)
        hashes.update(digests)
        identities.update(originals)


def train(train_paths, calibration_paths, output):
    train_records, calibration_records = read(train_paths), read(calibration_paths)
    audit_splits(train_records, calibration_records)
    fit, cutoff = partition_calibration(calibration_records)
    audit_splits(train_records, fit, cutoff)
    vectorizer, models = fit_models(train_records)
    policies = {
        name: fit_policy(list(predictions(fit, vectorizer, model, name)),
                         list(predictions(cutoff, vectorizer, model, name)))
        for name, model in models.items()
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((vectorizer, models, policies), output, compress=3)
    return dict(train_documents=len(train_records), calibration_fit_documents=len(fit),
                cutoff_documents=len(cutoff), thresholds={name: p[2] for name, p in policies.items()})


def assess(paths, artifact, prior):
    records = read(paths)
    audit_splits(read(prior), records)
    vectorizer, models, policies = joblib.load(artifact)
    report = {}
    for source in ("all", *sorted({r["source"] for r in records})):
        cohort = [r for r in records if source == "all" or r["source"] == source]
        report[source] = {
            "documents": len(cohort),
            "baseline_ms_median": median(r["baseline_ms"] for r in cohort),
            "crop_stage_ms_median": median(r["crop_ms"] for r in cohort),
            "baseline": evaluate((field, item, None) for field, item in slots(cohort)),
            "agreement": evaluate((field, item, agree(item) if item["baseline"] is None else None)
                                  for field, item in slots(cohort)),
            "reachable": {
                field: {
                    "present": sum(item["truth"] is not None for f, item in slots(cohort) if f == field),
                    "page": sum(any(c["correct"] and c["source"] != "crop" for c in item["candidates"])
                                for f, item in slots(cohort) if f == field),
                    "union": sum(any(c["correct"] for c in item["candidates"])
                                 for f, item in slots(cohort) if f == field),
                }
                for field in FIELDS
            },
        }
        for name, model in models.items():
            start = perf_counter()
            outputs = list(predictions(cohort, vectorizer, model, name))
            transformer, calibrator, thresholds = policies[name]
            probabilities = calibrated(outputs, transformer, calibrator)
            probability_stream = iter(probabilities)
            picked = []
            for field, item, candidate, _ in outputs:
                if candidate is not None:
                    probability = next(probability_stream)
                    threshold = thresholds[field]
                    if threshold is None or probability < threshold:
                        candidate = None
                picked.append((field, item, candidate))
            labels = [label for _, label in calibration_examples(outputs)]
            ranking_ms = (perf_counter() - start) * 1000 / len(cohort)
            report[source][name] = dict(
                metrics=evaluate(picked), ranked_only=evaluate((f, i, c) for f, i, c, _ in outputs),
                brier=float(brier_score_loss(labels, probabilities)) if labels else None,
                calibrated_predictions=len(labels),
                reliability_bins=reliability(labels, probabilities),
                ranking_ms_per_document=ranking_ms,
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--calibration", type=Path, nargs="+", required=True)
    parser.add_argument("--test", type=Path, nargs="+")
    args = parser.parse_args()
    if args.test:
        report = assess(args.test, args.artifact, args.train + args.calibration)
    else:
        report = train(args.train, args.calibration, args.artifact)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
