"""Two dense layers, explicit derivatives, and central differences for teaching."""
import numpy as np


def initialize(inputs, hidden=4, seed=8):
    rng = np.random.default_rng(seed)
    return {"w1": rng.normal(0, np.sqrt(2/inputs), (inputs, hidden)),
            "b1": np.zeros(hidden), "w2": rng.normal(0, 1/np.sqrt(hidden), hidden), "b2": np.zeros(1)}


def forward(x, p):
    pre = x @ p["w1"] + p["b1"]
    hidden = np.maximum(pre, 0)
    return hidden @ p["w2"] + p["b2"], pre, hidden


def loss_and_gradient(x, y, p):
    logits, pre, hidden = forward(x, p)
    loss = np.mean(np.logaddexp(0, logits)-y*logits)
    residual = (np.exp(-np.logaddexp(0, -logits))-y)/len(y)
    hidden_grad = residual[:, None] * p["w2"] * (pre > 0)
    gradients = {"w1": x.T @ hidden_grad, "b1": hidden_grad.sum(0),
                 "w2": hidden.T @ residual, "b2": np.array([residual.sum()])}
    return float(loss), gradients


def check_gradients(x, y, p, epsilon=1e-5):
    """Return maximum absolute analytic-vs-numeric discrepancy per parameter."""
    _, analytical = loss_and_gradient(x, y, p)
    differences = {}
    for name, parameter in p.items():
        numeric = np.zeros_like(parameter)
        for index in np.ndindex(parameter.shape):
            plus = {**p, name: parameter.copy()}
            minus = {**p, name: parameter.copy()}
            plus[name][index] += epsilon
            minus[name][index] -= epsilon
            numeric[index] = (loss_and_gradient(x, y, plus)[0]-loss_and_gradient(x, y, minus)[0])/(2*epsilon)
        differences[name] = float(np.max(np.abs(numeric-analytical[name])))
    return differences


def fit(x, y, hidden=4, rate=.1, steps=200, seed=8):
    parameters = initialize(x.shape[1], hidden, seed)
    history = []
    for _ in range(steps):
        loss, gradients = loss_and_gradient(x, y, parameters)
        history.append(loss)
        for name in parameters:
            parameters[name] -= rate*gradients[name]
    history.append(loss_and_gradient(x, y, parameters)[0])
    return parameters, history
