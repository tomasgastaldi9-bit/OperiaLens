"""Small educational binary CART implementation using NumPy arrays."""
from dataclasses import dataclass

import numpy as np


def impurity(p, criterion="gini"):
    if criterion == "gini":
        return 2*p*(1-p)
    if criterion != "entropy":
        raise ValueError("Unknown impurity")
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -(np.where(p > 0, p*np.log2(p), 0) + np.where(p < 1, (1-p)*np.log2(1-p), 0))


@dataclass
class Node:
    rate: float
    samples: int
    column: int | None = None
    threshold: float | None = None
    gain: float = 0.
    left: "Node | None" = None
    right: "Node | None" = None


def fit(x, y, *, depth=3, min_leaf=5, criterion="gini"):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=int)
    if x.ndim != 2 or y.shape != (len(x),) or not len(x) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected nonempty features and binary labels")
    if not np.isfinite(x).all() or depth < 0 or min_leaf < 1:
        raise ValueError("Expected finite features and nonnegative tree limits")

    def grow(indices, remaining):
        n = len(indices)
        positives = y[indices].sum()
        node = Node(float(positives/n), n)
        if not remaining or n < 2*min_leaf or positives in (0, n):
            return node
        parent = impurity(node.rate, criterion)
        best = (0., None, None)
        for col in range(x.shape[1]):
            ordered = indices[np.argsort(x[indices, col], kind="stable")]
            values = x[ordered, col]
            cuts = np.flatnonzero(values[:-1] < values[1:]) + 1
            cuts = cuts[(cuts >= min_leaf) & (cuts <= n-min_leaf)]
            if not len(cuts):
                continue
            left = np.cumsum(y[ordered])[cuts-1]
            gains = parent - (cuts*impurity(left/cuts, criterion) +
                              (n-cuts)*impurity((positives-left)/(n-cuts), criterion))/n
            slot = int(np.argmax(gains))
            cut = cuts[slot]
            if gains[slot] > best[0]:
                best = (float(gains[slot]), col, float((values[cut-1]+values[cut])/2))
        node.gain, node.column, node.threshold = best
        if node.column is not None:
            left = x[indices, node.column] <= node.threshold
            node.left = grow(indices[left], remaining-1)
            node.right = grow(indices[~left], remaining-1)
        return node

    impurity(.5, criterion)
    return grow(np.arange(len(x)), depth)


def predict(root, x):
    scores = []
    for row in np.asarray(x):
        node = root
        while node.column is not None:
            node = node.left if row[node.column] <= node.threshold else node.right
        scores.append(node.rate)
    return np.asarray(scores)
