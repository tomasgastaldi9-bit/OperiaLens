import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from operia.audit_candidates import audit, candidates
from operia.audit_dataset import STYLES, degrade_v2, render_v2
from operia.audit_ocr import Configuration, aggregate, load_frozen, metrics, read, rotation, rows
from operia.dataset import FIELDS, degrade, digest, render
from operia.pilot import SPLITS


def token(text, x, y, width=35, height=12):
    return dict(text=text, box=[x, y, x+width, y+height], confidence=95)


def test_order_free_lower_bound():
    score = metrics("Invoice 123 Vendor", "Vendor Invoice 123")
    assert score["word_edits"] > 0
    assert score["bag_word_errors"] == 0
    assert metrics("same same", "same")["bag_word_errors"] == 1


def test_micro_and_macro_differ_on_variable_page_lengths():
    scores = aggregate([metrics("a", "b"), metrics("a b c d", "a b c d")])
    assert scores["wer_micro"] == .2
    assert scores["wer_macro"] == .5
    assert scores["cer_micro"] == .125
    assert scores["cer_macro"] == .5


def test_row_grouping_is_scale_relative():
    words = [token("First", 0, 0), token("line", 55, 4), token("Second", 0, 20)]
    scaled = [{**t, "box": [3*v for v in t["box"]]} for t in words]
    assert [len(r) for r in rows(words)] == [2, 1]
    assert [len(r) for r in rows(scaled)] == [2, 1]


def test_below_label_and_rule_rejection_remain_in_candidates():
    words = [token("Sales", 15, 20), token("Tax:", 55, 20), token("12,34", 15, 44)]
    results = candidates(words)
    tax = next(c for c in results if c["field"] == "tax")
    assert tax["value"] == "12.34"
    assert tax["rule_rejection"] is None
    assert tax["features"]["label_relation"]["dy"] == 2
    assert next(c for c in results if c["field"] == "total")["rule_rejection"] == "missing_label"


def test_ambiguous_ground_truth_produces_unlabeled_candidates():
    words = [token("Amount", 15, 20, 46), token("Due:", 67, 20), token("12.34", 111, 20)]
    result, _, _ = audit(dict(values=dict.fromkeys(FIELDS), tokens=words, evidence=[]), words)
    assert any(c["field"] == "total" and c["supervised_label"] is None for c in result)


def test_v2_bounded_and_same_reference_values_for_all_families():
    signatures = set()
    for family in range(30):
        _, original, _, _, _ = render(family, family, True)
        _, revised, tokens, evidence, _ = render_v2(family, family)
        assert revised == original
        assert {e["field"] for e in evidence} == {k for k, v in revised.items() if v is not None}
        assert all(0 <= x < w <= 760 and 0 <= y < h <= 510 for x, y, w, h in (t["box"] for t in tokens))
        for left, right in zip(tokens, tokens[1:]):
            if left["line"] == right["line"]:
                assert left["box"][2] <= right["box"][0]
        signatures.add(tuple((t["text"], tuple(t["box"][:2])) for t in tokens if t["text"].endswith(":")))
    assert len(signatures) == 30
    assert len(STYLES) == 6
    assert len(SPLITS["test"]) == 6


def test_shadow_preserves_dark_foreground_and_determinism():
    clean = np.full((510, 760), 255, np.uint8)
    clean[0:20, 185:255] = 24
    first, matrix = degrade_v2(clean, "shadow_noise", 7)
    second, _ = degrade_v2(clean, "shadow_noise", 7)
    assert np.array_equal(first, second)
    assert np.allclose(matrix, np.eye(3))
    assert 6 < np.median(first[0:20, 185:255]) < 22


def test_frozen_hash_guard(tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(b"before")
    metadata = json.dumps([dict(id="one", file=path.name, sha256=digest(path))])
    assert load_frozen(tmp_path, metadata)
    path.write_bytes(b"after")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_frozen(tmp_path, metadata)


def test_rotated_invoice_recognition_and_coordinates(tmp_path):
    clean, _, _, _, _ = render(2, 2)
    image, _ = degrade(clean, "rotation", 2)
    angle, _ = rotation(image)
    assert angle == -5
    path = tmp_path / "rotated.png"
    assert cv2.imwrite(str(path), image)
    output = read(path, Configuration(psm=6, method="flatten", deskew=True, scale=2))
    assert output["angle"] == -5
    assert "INVOICE" in output["text"]
    assert any(t["box"] != t["image_box"] for t in output["tokens"])


def test_historical_configuration_artifacts_are_present():
    root = Path("reports")
    assert json.loads((root / "ocr.json").read_text())["evaluations"] == 144
    assert json.loads((root / "pilot.json").read_text())["overall"]["before_filters"] == 2418
