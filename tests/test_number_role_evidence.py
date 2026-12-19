from fastapi.testclient import TestClient

from operia.number_role_benchmark import fixture
from operia.number_role_evidence import competing_number_evidence, number_role_conflict
from operia.serving.api import create_app


def token(text, left, right, top=70):
    box = [left, top, right, top + 10]
    return dict(text=text, box=box, image_box=box)


def test_equal_invoice_and_date_strings_remain_distinct_by_evidence_box():
    date = "12/08/2026"
    tokens = [token("Issue date:", 20, 85), token(date, 200, 265),
              token("Invoice number:", 20, 105, 105), token(date, 200, 265, 105)]
    competing = competing_number_evidence(tokens)
    assert number_role_conflict(date, tokens[1]["box"], competing) == "invoice_number_is_date"
    assert number_role_conflict(date, tokens[3]["box"], competing) is None


def test_purchase_order_label_is_separate_from_an_invoice_identifier_with_po_prefix():
    tokens = [token("PO No.:", 20, 65), token("PO-218", 200, 245),
              token("Invoice #", 20, 65, 105), token("PO-218", 200, 245, 105)]
    competing = competing_number_evidence(tokens)
    assert number_role_conflict("PO-218", tokens[1]["box"], competing) == "invoice_number_is_purchase_order"
    assert number_role_conflict("PO-218", tokens[3]["box"], competing) is None
    assert not competing_number_evidence(tokens[2:])


def test_purchase_order_misread_as_ro_keeps_its_value_and_label_out_of_invoice_number():
    tokens = [token("RO.", 20, 44), token("26-003", 205, 252)]
    competing = competing_number_evidence(tokens)
    assert number_role_conflict("26-003", tokens[1]["box"], competing) == "invoice_number_is_purchase_order"
    assert number_role_conflict("RO.", tokens[0]["box"], competing) == "invoice_number_is_purchase_order"
    assert not competing_number_evidence(tokens[:1])


def test_served_worker_keeps_role_conflicts_blank(monkeypatch):
    token_value = "synthetic-number-role-test-token"
    monkeypatch.setenv("OPERIA_API_TOKEN", token_value)
    monkeypatch.setenv("OPERIA_WORKERS", "1")
    monkeypatch.setenv("OPERIA_REVIEW_NUMBER_HEADER", "1")
    monkeypatch.setenv("OPERIA_REVIEW_NUMBER_LABEL", "1")
    monkeypatch.setenv("OPERIA_REVIEW_NUMBER_AGREEMENT", "1")
    with TestClient(create_app()) as client:
        for scenario, reason in (("date_only", "invoice_number_is_date"),
                                 ("purchase_order_only", "invoice_number_is_purchase_order")):
            data, _, _, _ = fixture(scenario, 1)
            response = client.post("/v1/extract?route=ocr", content=data, headers={
                "Authorization": f"Bearer {token_value}", "Content-Type": "image/png",
            })
            assert response.status_code == 200
            number = response.json()["fields"]["invoice_number"]
            assert number["value"] is None and number["evidence_box"] is None
            assert number["abstention_reason"] == reason
