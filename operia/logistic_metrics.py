"""Evaluate the candidate score and its document-level retrieval policy."""
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             log_loss, precision_recall_curve, roc_auc_score)

from operia.dataset import FIELDS


def safe(a, b):
    return a/b if b else 0.


def prf(tp, predicted, expected):
    return dict(precision=safe(tp, predicted), recall=safe(tp, expected),
                f1=safe(2*tp, predicted+expected))


def candidate_metrics(y, scores, curves=False):
    ok = y >= 0
    y, scores = y[ok], scores[ok]
    tn, fp, fn, tp = confusion_matrix(y, scores >= .5, labels=[0, 1]).ravel().tolist()
    result = dict(confusion_matrix=[[tn, fp], [fn, tp]], threshold=.5,
                  **prf(tp, tp+fp, tp+fn), average_precision=float(average_precision_score(y, scores)),
                  roc_auc=float(roc_auc_score(y, scores)), log_loss=float(log_loss(y, scores, labels=[0, 1])),
                  brier=float(brier_score_loss(y, scores)))
    bins = []
    assignments = np.minimum((scores*10).astype(int), 9)
    for i in range(10):
        take = assignments == i
        if take.any():
            bins.append(dict(bin=i, count=int(take.sum()), mean_score=float(scores[take].mean()),
                             positive_rate=float(y[take].mean())))
    result.update(calibration=bins, ece=sum(b["count"]*abs(b["mean_score"]-b["positive_rate"]) for b in bins)/len(y))
    if curves:
        precision, recall, thresholds = precision_recall_curve(y, scores, drop_intermediate=True)
        result["pr_curve"] = dict(precision=precision.tolist(), recall=recall.tolist(), thresholds=thresholds.tolist())
    return result


def group_candidates(metadata, scores, *, deterministic=False):
    grouped = defaultdict(dict)
    for i, (row, score) in enumerate(zip(metadata, scores, strict=True)):
        if deterministic and row["rule_rejection"] is not None:
            continue
        options = grouped[row["image_id"], row["field"]]
        value = row["value"]
        if value not in options or score > options[value][0]:
            options[value] = (float(score), i, value)
    return {key: sorted(values.values(), key=lambda entry: (-entry[0], entry[1]))
            for key, values in grouped.items()}


def choose(options, threshold, margin, deterministic=False):
    if not options or (deterministic and len(options) != 1) or options[0][0] < threshold:
        return None
    if len(options) > 1 and (options[0][0] == options[1][0] or options[0][0]-options[1][0] < margin):
        return None
    return options[0]


class DocumentEvaluation:
    def __init__(self, table):
        self.labels = table["y"]
        self.metadata = table["metadata"]
        self.documents = table["documents"]
        self.available_values, self.available_positive = defaultdict(set), set()
        for row, label in zip(self.metadata, self.labels, strict=True):
            key = row["image_id"], row["field"]
            self.available_values[key].add(row["value"])
            if label == 1:
                self.available_positive.add(key)

    def evaluate(self, ranking, threshold, margin, *, deterministic=False, details=False):
        groups = defaultdict(Counter)
        predictions = []
        for doc in self.documents:
            exact_values = True
            exact_evidence = True
            for field in FIELDS:
                key = doc["id"], field
                expected = doc["values"][field]
                selected = choose(ranking.get(key), threshold, margin, deterministic)
                value = selected[2] if selected else None
                value_ok = value == expected
                evidence_ok = ((self.labels[selected[1]] == 1) if selected else expected is None)
                exact_values &= value_ok
                exact_evidence &= evidence_ok
                stats = dict(slots=1, expected=expected is not None, predicted=selected is not None,
                             value_correct=value_ok, evidence_correct=evidence_ok,
                             value_tp=value_ok and expected is not None,
                             evidence_tp=evidence_ok and expected is not None,
                             null_predictions=expected is None and selected is not None,
                             null_fields=expected is None,
                             value_reachable=expected is not None and expected in self.available_values.get(key, ()),
                             evidence_reachable=key in self.available_positive)
                for bucket in ("overall", f"field/{field}", f"profile/{doc['profile']}"):
                    groups[bucket].update(stats)
                if details:
                    row = self.metadata[selected[1]] if selected else None
                    predictions.append(dict(image_id=doc["id"], profile=doc["profile"], field=field,
                                            expected=expected, value=value, value_correct=value_ok,
                                            evidence_correct=evidence_ok, score=selected[0] if selected else None,
                                            candidate_index=row["candidate_index"] if row else None,
                                            box=row["box"] if row else None, candidate_rejected=bool(row and row["rule_rejection"]),
                                            evidence_reachable=stats["evidence_reachable"]))
            for bucket in ("overall", f"profile/{doc['profile']}"):
                groups[bucket].update(documents=1, exact_values=exact_values, exact_evidence=exact_evidence)
        summary = {}
        for name, c in groups.items():
            summary[name] = {**c, "value": prf(c["value_tp"], c["predicted"], c["expected"]),
                             "evidence": prf(c["evidence_tp"], c["predicted"], c["expected"]),
                             "value_accuracy": safe(c["value_correct"], c["slots"]),
                             "evidence_accuracy": safe(c["evidence_correct"], c["slots"]),
                             "coverage": safe(c["predicted"], c["slots"]),
                             "abstentions": c["slots"]-c["predicted"],
                             "value_ceiling": safe(c["value_reachable"], c["expected"]),
                             "evidence_ceiling": safe(c["evidence_reachable"], c["expected"])}
        summary["macro_value_f1"] = float(np.mean([summary[f"field/{field}"]["value"]["f1"] for field in FIELDS]))
        summary["macro_evidence_f1"] = float(np.mean([summary[f"field/{field}"]["evidence"]["f1"] for field in FIELDS]))
        return summary, predictions
