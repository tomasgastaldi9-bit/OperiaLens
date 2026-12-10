import numpy as np
import pytest
import torch

from operia.attention_numpy import attention, project


def test_two_head_masked_attention_matches_torch():
    generator = np.random.default_rng(9)
    x = generator.normal(size=(2, 4, 3))
    q, k, v = project(x, *[generator.normal(size=(3, 3)) for _ in range(3)])
    mask = np.tri(4, dtype=bool)
    actual, weights = attention(q, k, v, mask)
    expected = torch.nn.functional.scaled_dot_product_attention(
        *(torch.from_numpy(a) for a in (q,k,v)), attn_mask=torch.from_numpy(mask))
    np.testing.assert_allclose(actual, expected.numpy(), atol=1e-12)
    np.testing.assert_allclose(weights.sum(-1), 1.)
    np.testing.assert_array_equal(weights[:, ~mask], 0.)


def test_attention_rejects_empty_mask():
    with pytest.raises(ValueError, match="visible"):
        attention(np.ones((2,2)), np.ones((2,2)), np.ones((2,2)), np.zeros((2,2), dtype=bool))
