import numpy as np

from operia.tree_numpy import fit, impurity, predict


def test_impurity_and_perfect_split():
    x = np.array([[0], [1], [2], [3]])
    y = [0, 0, 1, 1]
    assert impurity(.5) == .5 and impurity(.5, "entropy") == 1
    assert impurity(0., "entropy") == 0
    root = fit(x, y, depth=1, min_leaf=1, criterion="entropy")
    assert root.threshold == 1.5 and root.gain == 1
    np.testing.assert_array_equal(predict(root, x), y)
    assert fit(x, y, depth=0, min_leaf=1).column is None
    assert fit(x, y, depth=5, min_leaf=3).column is None
