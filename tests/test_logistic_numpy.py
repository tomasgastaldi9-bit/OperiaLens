import numpy as np

from operia.logistic_numpy import fit, objective, sigmoid


def test_stable_sigmoid_and_finite_difference():
    np.testing.assert_allclose(sigmoid([-1000, 0, 1000]), [0, .5, 1])
    x, y = np.array([[1., 2.], [-1., .5], [2., -.3]]), np.array([1., 0., 1.])
    theta = np.array([.2, -.3, .1])
    def loss(p):
        return objective(x, y, p[:2], p[2], .1)[0]
    _, dw, db = objective(x, y, theta[:2], theta[2], .1)
    delta = np.eye(3)*1e-6
    approx = [(loss(theta+d)-loss(theta-d))/(2e-6) for d in delta]
    np.testing.assert_allclose(np.r_[dw, db], approx, atol=1e-8)
    assert fit(x, y)[2][-1] < fit(x, y)[2][0]
