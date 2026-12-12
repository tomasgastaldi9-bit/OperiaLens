from operia.header_policy_experiment import supplemental_headers


def row(text, y=0, x=0):
    result = []
    for word in text.split():
        width = 7 * len(word)
        box = [x, y, x+width, y+12]
        result.append({"text": word, "box": box, "image_box": box})
        x += width + 5
    return result


EMPTY = {"invoice_number": (None, None), "date": (None, None)}


def test_invoice_number_uses_invoice_label_preserving_zeroes_and_evidence():
    page = row("PO number: 00222", 20) + row("INVOICE # 000319", 40)
    recovered = supplemental_headers(page, EMPTY)
    assert recovered["invoice_number"] == ("000319", page[-1]["box"])
    assert supplemental_headers(page + row("Invoice ID 000444", 90), EMPTY)["invoice_number"][0] is None
    assert supplemental_headers(row("Invoice No. 000319"), EMPTY)["invoice_number"][0] == "000319"


def test_named_month_issue_replaces_due_date_with_its_own_evidence():
    issue = row("Invoice Date 23 - Sep - 2026", 40)
    due = row("Due Date 01-Oct-2026", 90)
    baseline = {**EMPTY, "date": ("2026-10-01", due[-1]["box"])}
    value, box = supplemental_headers(issue + due, baseline)["date"]
    assert value == "2026-09-23"
    assert box == [issue[2]["box"][0], 40, issue[-1]["box"][2], 52]


def test_generic_date_requires_nearby_invoice_number_and_abstains_on_ambiguity():
    number = row("Invoice ID 000319", 25)
    assert supplemental_headers(row("Date 23-Sep-2026", 49) + number, EMPTY)["date"][0] == "2026-09-23"
    assert supplemental_headers(row("Date 23-Sep-2026", 180) + number, EMPTY)["date"][0] is None
    assert supplemental_headers(row("Invoice Date 06/09/2026", 49) + number, EMPTY)["date"][0] is None
    assert supplemental_headers(row("Invoice Date 31-Feb-2026"), EMPTY)["date"][0] is None
