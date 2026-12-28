from decimal import Decimal

import numpy as np

from operia.advanced_features import arithmetic_features, derive, fit_numeric, transform_numeric


def test_decimal_consistency_accepts_negative_tax_and_requires_distinct_evidence():
    subtotal, tax, total = (1, 2, 3, 4), (2, 3, 4, 5), (5, 6, 7, 8)
    pools = {"subtotal": [(subtotal, Decimal("10.10"))], "tax": [(tax, Decimal("-.20"))]}
    result = arithmetic_features("total", total, Decimal("9.90"), pools)
    assert result["arithmetic_exact"] == 1 and result["arithmetic_residual"] == 0
    assert arithmetic_features("total", tax, Decimal("9.90"), pools)["arithmetic_exact"] is None
    assert arithmetic_features("total", total, Decimal("9.90"), {**pools, "tax": []})["arithmetic_exact"] is None


def test_geometry_uses_own_and_competing_ocr_labels():
    tokens = [dict(text="Subtotal:", box=[20, 20, 70, 32]),
              dict(text="Amount", box=[20, 80, 70, 92]), dict(text="Due:", box=[75, 80, 100, 92])]
    near = dict(field="subtotal", value="10.00", corrected_box=[78, 20, 120, 32], confidence=92)
    far = dict(field="subtotal", value="11.00", corrected_box=[110, 80, 150, 92], confidence=99)
    a, b = derive(tokens, [near, far])
    assert a["vertical_overlap"] == 1 and a["own_minus_other"] < 0
    assert a["relative_rank"] < b["relative_rank"] and b["own_minus_other"] > 0
    assert a["subtotal:anchor_cost"] == a["anchor_cost"]
    assert a["tax:anchor_cost"] == 0


def test_missing_numeric_values_preserve_indicator():
    fitted = fit_numeric(np.array([[1.], [3.], [np.nan]]))
    actual = transform_numeric(np.array([[np.nan], [4.]]), fitted)
    assert actual[0].tolist() == [0, 1]
    assert actual[1, 0] > 2


def test_candidate_ranks_keep_ties_and_exclude_the_neighbor_boundary():
    tokens = [dict(text="Subtotal:", box=[10, 20, 48, 32])]
    first = dict(field="subtotal", value="10.00", corrected_box=[50, 20, 70, 32], confidence=90)
    same = {**first}
    boundary = dict(field="subtotal", value="11.00", corrected_box=[50, 38, 70, 50], confidence=95)

    a, b, c = derive(tokens, [first, same, boundary])
    assert a == b
    assert a["relative_rank"] == 0 and c["relative_rank"] == 1
    assert a["confidence_rank"] == .5 and c["confidence_rank"] == 0
    assert a["neighbor_count"] == 1 and c["neighbor_count"] == 0
    assert a["gap_to_other_candidate"] == a["anchor_cost"] - c["anchor_cost"]
