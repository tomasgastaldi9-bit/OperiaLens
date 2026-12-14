import pytest

from operia.ml_v4_models import agree, audit_splits, evaluate, features, reliability


def candidate(value, source, *, correct=False, anchor=None):
    return dict(value=value, source=source, box=[20, 30, 120, 45], confidence=89,
                label_edits=0, rule_rejection=None, anchor_value=anchor, correct=correct)


def test_features_ignore_reference_labels():
    page = candidate("INV-001", "page")
    crop = candidate("INV-001", "crop", correct=True, anchor="INV-001")
    encoded = features("invoice_number", crop, [page, crop])
    assert encoded["corroborated"]
    assert encoded == features("invoice_number", {**crop, "correct": False}, [page, crop])


def test_agreement_abstains_on_distinct_supported_values():
    first = candidate("INV-001", "crop", anchor="INV-001")
    second = candidate("INV-002", "crop", anchor="INV-002")
    assert agree({"candidates": [first]}) == first
    assert agree({"candidates": [first, second]}) is None


def test_policy_counts_grounding_errors_separately_from_wrong_values():
    item = dict(baseline=None, truth="INV-001", baseline_grounded=False)
    wrong_location = candidate("INV-001", "crop")
    counts = evaluate([("invoice_number", item, wrong_location)])["invoice_number"]
    assert counts["correct"] == counts["new_ungrounded"] == 1
    assert counts["new_wrong"] == counts["grounded"] == 0


def test_audit_rejects_same_original_even_with_different_template_and_image():
    train = [dict(source="v3", template="v3:1", image_sha256="abc", id="v3:42:clean")]
    test = [dict(source="v3", template="v3:2", image_sha256="def", id="v3:42:jpeg")]
    with pytest.raises(ValueError, match="Overlapping"):
        audit_splits(train, test)


def test_reliability_keeps_empty_bins_and_includes_probability_one():
    bins = reliability([0, 1], [0.1, 1.0])
    assert bins[0] == dict(count=1, observed=0, predicted=.1)
    assert bins[1]["count"] == 0
    assert bins[-1] == dict(count=1, observed=1, predicted=1)
