from operia.number_column_locator import locate_column_number


def cell(text, box):
    return dict(text=text, box=box, image_box=box)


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
