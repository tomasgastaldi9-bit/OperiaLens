from operia.public_invoice_benchmark import metrics, reconciled_amounts, references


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
