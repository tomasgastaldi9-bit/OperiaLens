"""A small full-batch logistic regression for learning the mathematics."""
import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -np.asarray(z, dtype=float)))


def objective(x, y, w, b, l2=0.0):
    logits = x @ w + b
    loss = np.mean(np.logaddexp(0, logits) - y * logits) + l2 * (w @ w) / 2
    residual = sigmoid(logits) - y
    return float(loss), x.T @ residual / len(y) + l2*w, float(residual.mean())


def fit(x, y, *, rate=.1, steps=300, l2=.01):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    w, b = np.zeros(x.shape[1]), 0.
    history = []
    for _ in range(steps):
        loss, dw, db = objective(x, y, w, b, l2)
        history.append(loss)
        w -= rate * dw
        b -= rate * db
    history.append(objective(x, y, w, b, l2)[0])
    return w, b, history
