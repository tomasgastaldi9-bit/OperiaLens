from operia.number_column_locator import locate_aligned_column_number, locate_column_number


def cell(text, box, confidence=96):
    return dict(text=text, box=box, image_box=box, confidence=confidence)


NUMBER_LABEL = cell("Invoice number", [30, 20, 140, 30])
NUMBER = cell("INV-008", [300, 20, 370, 30])
RIGHT_LABEL = cell("رقم الفاتورة", [525, 20, 600, 31])


def test_links_value_between_columns_on_the_invoice_row():
    side_text = cell("Supplier", [0, 20, 22, 30])
    po_label = cell("Purchase order", [30, 42, 150, 52])
    po = cell("PO-009", [300, 42, 365, 52])
    assert locate_column_number([NUMBER_LABEL, po, RIGHT_LABEL, side_text, po_label, NUMBER]) == {
        "value": "INV-008", "box": NUMBER["box"],
    }
    assert locate_column_number([NUMBER_LABEL, po, RIGHT_LABEL]) is None


def test_abstains_for_competing_or_unanchored_identifiers():
    for other in (
        cell("PO 009", [390, 20, 450, 30]),
        cell("Purchase order", [400, 20, 480, 30]),
        cell("ABC-123", [400, 20, 480, 30]),
        cell("Invoice number", [30, 42, 140, 52]),
    ):
        assert locate_column_number([NUMBER_LABEL, NUMBER, other, RIGHT_LABEL]) is None
    assert locate_column_number([NUMBER_LABEL, NUMBER]) is None
    assert locate_column_number([cell("Invoice number:008", NUMBER_LABEL["box"]), NUMBER, RIGHT_LABEL]) is None


def test_does_not_use_aligned_date_or_purchase_order_as_invoice_number():
    for value in ("PO-009", "12/08/2026", "2026-08-12"):
        assert locate_column_number([NUMBER_LABEL, cell(value, NUMBER["box"]), RIGHT_LABEL]) is None


def test_issue_date_supports_number_column_with_noise_on_right():
    fragment = cell("a9)", [620, 20, 641, 30], confidence=75)
    date_label = cell("Issue date", [30, 44, 94, 54])
    date = cell("12/08/2026", [302, 44, 368, 54])
    header = [NUMBER_LABEL, NUMBER, RIGHT_LABEL, fragment]
    assert locate_column_number([*header, date_label, date]) is None
    assert locate_aligned_column_number([*header, date_label, date]) == {
        "value": "INV-008", "box": NUMBER["box"],
    }
    assert locate_aligned_column_number(header) is None
    assert locate_aligned_column_number([*header, date_label, cell(date["text"], [415, 44, 478, 54])]) is None


def test_date_alignment_does_not_override_competing_number_or_purchase_order():
    date_row = [cell("Issue date", [30, 44, 94, 54]), cell("12/08/2026", [302, 44, 368, 54])]
    for text, confidence in (("PO-012", 33), ("INV-012", 30), ("123)", 30), ("x5)", 95), ("a123)", 30)):
        competing = cell(text, [620, 20, 641, 30], confidence=confidence)
        assert locate_aligned_column_number([NUMBER_LABEL, NUMBER, RIGHT_LABEL, competing, *date_row]) is None
    po = cell("P0-008", NUMBER["box"])
    noise = cell("a9)", [620, 20, 641, 30], confidence=70)
    assert locate_aligned_column_number([NUMBER_LABEL, po, RIGHT_LABEL, noise, *date_row]) is None
