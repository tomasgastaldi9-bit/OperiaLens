import numpy as np

from operia.mlp_numpy import check_gradients, fit, forward, initialize


def test_forward_and_backprop_on_non_kink_inputs():
    x = np.array([[.5, .9], [.7, -1.], [-.5, .4], [-1., -.7]])
    y = np.array([1., 1., 0., 0.])
    p = initialize(2)
    assert forward(x, p)[0].shape == (4,)
    assert max(check_gradients(x, y, p).values()) < 1e-8
    assert fit(x, y)[1][-1] < fit(x, y)[1][0]
