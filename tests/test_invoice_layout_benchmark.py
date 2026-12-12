from operia.invoice_layout_benchmark import LAYOUTS, compare, score
from operia.public_invoice_benchmark import amount_evidence, header_evidence


def test_recovery_localizes_values_in_original_image_frame():
    tokens = [
        {"text": "Invoice", "box": [0, 0, 30, 10], "image_box": [10, 20, 40, 30]},
        {"text": "no:", "box": [35, 0, 55, 10], "image_box": [45, 20, 65, 30]},
        {"text": "0091", "box": [60, 0, 90, 10], "image_box": [70, 20, 100, 30]},
    ]
    assert header_evidence(tokens) == {"invoice_number": ("0091", [70, 20, 100, 30])}


def test_adjusted_totals_do_not_trigger_plain_row_recovery():
    for key in ("discount", "retention"):
        result = compare((key, LAYOUTS[key], 0, "native"))
        for field in ("subtotal", "tax", "total"):
            assert result["fields"][field]["recovery"] is None
        assert result["route"] == "pdf_native"


def test_reordered_columns_can_satisfy_sum_with_wrong_assignment():
    tokens = [
        {"text": word, "box": [i * 45, 0, i * 45 + 40, 12]}
        for i, word in enumerate("Total $ 14,50 $ 140,00 $ 154,50".split())
    ]
    recovered = amount_evidence(tokens)
    result = {
        "fields": {
            "subtotal": {
                "expected": "140.00",
                "expected_box": recovered["tax"][1],
                "baseline": [None, None],
                "recovery": recovered["subtotal"],
            }
        }
    }
    assert score([result])["subtotal"]["with_fallback_wrong"] == 1
    assert score([result])["subtotal"]["with_fallback_grounded"] == 0
