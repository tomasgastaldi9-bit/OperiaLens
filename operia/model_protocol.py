"""Utilities for the next session's grouped training and document-level ranking."""
from collections import defaultdict

import numpy as np

from operia.dataset import FIELDS


def grouped_folds(metadata, folds=5, seed=5):
    """Return full-row fit/holdout indices from an outer training partition."""
    families = sorted({row["family"] for row in metadata})
    if not 2 <= folds <= len(families):
        raise ValueError("Require at least two folds and one family per fold")
    rng = np.random.default_rng(seed)
    rng.shuffle(families)
    assignment = {family: i % folds for i, family in enumerate(families)}
    groups = np.array([assignment[row["family"]] for row in metadata])
    return [(np.flatnonzero(groups != i), np.flatnonzero(groups == i)) for i in range(folds)]


def select_values(scores, metadata, documents, *, threshold, margin):
    """Rank distinct values by probability, with an explicit abstention policy."""
    if not (0 <= threshold <= 1 and 0 <= margin <= 1):
        raise ValueError("Threshold and margin must be between zero and one")
    proposals = defaultdict(dict)
    for score, row in zip(scores, metadata, strict=True):
        if not 0 <= score <= 1:
            raise ValueError("Candidate score is not a probability")
        key = (row["image_id"], row["field"])
        value = row["value"]
        proposals[key][value] = max(score, proposals[key].get(value, 0))
    result = {}
    for doc in documents:
        fields = {}
        for field in FIELDS:
            options = sorted(proposals[(doc["id"], field)].items(), key=lambda item: (-item[1], item[0]))
            if not options or options[0][1] < threshold:
                fields[field] = None
                continue
            best, probability = options[0]
            if len(options) > 1 and (probability == options[1][1] or probability-options[1][1] < margin):
                fields[field] = None
            else:
                fields[field] = best
        result[doc["id"]] = fields
    return result
