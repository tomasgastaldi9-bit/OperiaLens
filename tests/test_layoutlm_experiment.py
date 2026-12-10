import numpy as np

from operia.layoutlm_experiment import encoded_matrices, references


def test_head_scaling_fits_only_to_labeled_fit_candidates():
    train = np.array([[1., 10.], [3., 20.], [1000., 1000.]])
    held = np.array([[500., 500.]])
    xf, xv, params = encoded_matrices(train, held, np.array([0,1,-1]))
    assert params["embedding_mean"] == [2.,15.]
    np.testing.assert_array_equal(xf[:2],[[-1.,-1.],[1.,1.]])
    assert xv[0,0] == 498


def test_references_reuse_same_documents_and_ceiling():
    ref = references()
    assert all(row["document"]["overall"]["documents"] == 100 for row in ref.values())
    assert all(row["document"]["overall"]["evidence_reachable"] == 497 for row in ref.values())
    assert ref["hybrid"]["document"]["overall"]["evidence_tp"] == 483
    assert ref["nonlinear_hybrid"]["document"]["overall"]["evidence_tp"] == 491
