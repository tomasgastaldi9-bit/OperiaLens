
from operia.dataset import FIELDS, digest, generate
from operia.extraction import extract, match_label, normalize
from operia.ocr import distance
from operia.pilot import SPLITS, positive


def test_deterministic_generation(tmp_path):
    inputs = [(0, 0, "baseline")]
    variants = ("clean", "blur", "low_contrast")
    first = generate(tmp_path / "first", inputs, variants)
    second = generate(tmp_path / "second", inputs, variants)
    assert first == second
    assert set(first[0]["values"]) == set(FIELDS)
    assert all(r["sha256"] == digest(tmp_path / "first" / r["file"]) for r in first)


def test_edit_distance_and_label_priority():
    assert distance("invoice", "invoce") == 1
    assert distance(["one", "three"], ["one", "two", "three"]) == 1
    assert match_label("subtota") == ("subtotal", 1)
    assert match_label("vndr") == (None, None)


def test_normalize_and_abstain():
    assert normalize("total", "1.234,56") == "1234.56"
    assert normalize("total", "1,234") is None
    assert normalize("date", "2025-02-29") is None
    result = extract("Subtotal: 10,00\nSales Tax: 1.00\nAmount Due: 15.00")
    assert result["arithmetic_valid"] is False
    assert result["values"]["total"] == "15.00"
    assert extract("Amount Due: 11.00 12.00")["values"]["total"] is None


def test_evidence_uses_field_value_and_geometry():
    ref = [{"field": "total", "value": "10.00", "box": [0, 0, 20, 20]}]
    assert positive(ref[0], ref)
    assert not positive({**ref[0], "box": [40, 40, 60, 60]}, ref)
    assert not positive({**ref[0], "field": "tax"}, ref)
    assert [len(split) for split in SPLITS.values()] == [18, 6, 6]
    assert len(set().union(*map(set, SPLITS.values()))) == 30
