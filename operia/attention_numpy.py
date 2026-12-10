"""Educational scaled dot-product attention using NumPy only."""
import numpy as np


def attention(query, key, value, keep=None):
    """Return weighted values and row-wise attention weights; True means attend."""
    q, k, v = (np.asarray(array, dtype=float) for array in (query, key, value))
    if q.ndim < 2 or k.shape[-1] != q.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise ValueError("Incompatible query, key and value shapes")
    logits = (q @ k.swapaxes(-1, -2))/np.sqrt(q.shape[-1])
    if keep is not None:
        valid = np.broadcast_to(keep, logits.shape)
        if not np.all(valid.any(axis=-1)):
            raise ValueError("Every query needs at least one visible key")
        logits = np.where(valid, logits, -np.inf)
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights @ v, weights


def project(inputs, wq, wk, wv):
    return inputs @ wq, inputs @ wk, inputs @ wv
