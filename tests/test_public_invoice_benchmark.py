from operia.public_invoice_benchmark import header_values, metrics, reconciled_amounts, references


def tokens(line, y=0):
    return [
        {"text": word, "box": [i * 50, y, i * 50 + 45, y + 12]}
        for i, word in enumerate(line.split())
    ]


def test_reconciled_total_row_refuses_conflicts_and_bad_sums():
    good = tokens("Total $ 1 200,00 $ 240,00 $ 1 440,00")
    assert reconciled_amounts(good) == ("1200.00", "240.00", "1440.00")
    assert reconciled_amounts(tokens("Total $ 20,00 $ 5,00 $ 24,00")) is None
    assert reconciled_amounts(good + tokens("Total $ 20,00 $ 5,00 $ 25,00", 100)) is None


def test_ambiguous_or_unlabeled_values_do_not_enter_denominators():
    parsed = {
        "header": {"invoice_no": "AB-123", "invoice_date": "02/03/2024", "seller": "Name and address"},
        "summary": {"total_net_worth": "$ 10,00", "total_vat": "$ 1,00", "total_gross_worth": "$ 11,00"},
    }
    expected = references(parsed)
    assert expected["supplier"] is expected["date"] is expected["currency"] is None
    assert expected["invoice_number"] == "AB-123"
    assert expected["total"] == "11.00"
    parsed["header"]["invoice_date"] = "02/13/2024"
    assert references(parsed)["date"] == "2024-02-13"
    scored = metrics([{"expected": None, "rules": "USD"}, {"expected": "11.00", "rules": "11.00"}], "rules")
    assert scored["scorable"] == scored["predicted"] == scored["correct"] == 1


def test_invoice_header_uses_explicit_issue_labels_and_preserves_leading_zeroes():
    page = (
        tokens("Invoice no : 00001234")
        + tokens("Date of issue: 13/02/2024", 100)
        + tokens("Due date: 28/02/2024", 200)
    )
    assert header_values(page) == {"invoice_number": "00001234", "date": "2024-02-13"}
    assert header_values(tokens("Invoice date: 2024-02-13")) == {"date": "2024-02-13"}


def test_invoice_header_abstains_on_conflicts_and_ambiguous_values():
    page = (
        tokens("Invoice no: 001234")
        + tokens("Invoice number: 009999", 100)
        + tokens("Date of issue: 02/03/2024", 200)
    )
    assert header_values(page) == {}
    assert header_values(tokens("Invoice date: 29/02/2023")) == {}
    assert header_values(tokens("Invoice no: 00001234 Purchase order: 123")) == {}
