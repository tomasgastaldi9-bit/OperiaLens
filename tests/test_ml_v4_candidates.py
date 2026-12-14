from operia.ml_v4_candidates import column_amounts, crop_value
from operia.ml_v4_data import synthetic_specs


def table_tokens(values, y=53):
    return [
        {"text": text, "box": [x, top, x+8*len(text), top+12]}
        for text, x, top in [
            ("Sales", 20, 20), ("tax", 65, 20), ("Amount", 200, 20), ("due", 252, 20),
            ("Subtotal", 400, 20), *[(text, x, y) for text, x in zip(values, (32, 212, 412), strict=True)],
        ]
    ]


def test_reordered_columns_assign_amounts_by_heading():
    columns = column_amounts(table_tokens(("18,50", "112,50", "100,00")))
    assert {field: items[0]["value"] for field, items in columns.items()} == {
        "subtotal": "100.00", "tax": "18.50", "total": "112.50",
    }
    assert columns["subtotal"][0]["box"][:2] == [412, 53]


def test_unaligned_rows_do_not_create_amount_candidates():
    assert column_amounts(table_tokens(("18,50", "112,50", "100,00"), y=90)) == {}


def test_local_number_parsing_preserves_zeroes_and_rejects_word_fragments():
    assert crop_value("invoice_number", "INV/001-10") == "INV/001-10"
    assert crop_value("invoice_number", "Invoice") is None
    assert crop_value("invoice_number", "INV/001 More") is None


def test_generated_splits_keep_layout_and_originals_together():
    seen_templates, seen_originals = set(), set()
    for split in ("train", "calibration", "test"):
        specs = list(synthetic_specs(split))
        templates = {(kind, template) for kind, template, *_ in specs}
        originals = {(kind, index) for kind, _, index, *_ in specs}
        assert not seen_templates & templates
        assert not seen_originals & originals
        seen_templates.update(templates)
        seen_originals.update(originals)
