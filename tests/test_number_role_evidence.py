from fastapi.testclient import TestClient

from operia.number_locale_benchmark import synthetic
from operia.number_localized import localized_number_evidence
from operia.number_role_benchmark import fixture
from operia.number_role_evidence import competing_number_evidence, number_role_conflict
from operia.pilot import overlap
from operia.serving.api import create_app


def token(text, left, right, top=70):
    box = [left, top, right, top + 10]
    return dict(text=text, box=box, image_box=box, confidence=98)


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


def test_reference_label_is_separate_from_an_explicit_inline_invoice_identifier():
    inline = token("Reference", 112, 165)
    column = token("Reference", 480, 533)
    tokens = [token("Invoice number:", 20, 107), inline, column]
    competing = competing_number_evidence(tokens)
    assert number_role_conflict("Reference", inline["box"], competing) is None
    assert number_role_conflict("Reference", column["box"], competing) == "invoice_number_is_reference_label"
    assert not competing_number_evidence(tokens, include_reference=False)


def test_reference_label_matching_does_not_block_real_codes():
    assert not competing_number_evidence([token("REFERENCE-204", 130, 225), token("AXION", 300, 340)])
    colon = token("Reference:", 112, 175)
    competing = competing_number_evidence([token("Invoice number:", 20, 107), colon])
    assert number_role_conflict("Reference", colon["box"], competing) == "invoice_number_is_reference_label"


def test_customer_reference_label_requires_adjacent_words():
    customer = token("Customer", 150, 230)
    reference = token("Reference", 234, 310)
    competing = competing_number_evidence([customer, reference])
    assert number_role_conflict("Customer", customer["box"], competing) == "invoice_number_is_reference_label"
    competing = competing_number_evidence([customer, token("Reference", 450, 526)])
    assert number_role_conflict("Customer", customer["box"], competing) is None


def test_localized_number_and_date_are_grounded_under_their_own_columns():
    invoice = token("OC-442", 20, 70, 94)
    date = token("02/06/2026", 210, 275, 94)
    po = token("OC-442", 355, 408, 94)
    tokens = [
        token("N.2 da fatura:", 20, 123), token("Data de emissão:", 210, 320),
        token("Pedido de compra:", 355, 480), invoice, date, po,
    ]
    suggestion, competing = localized_number_evidence(tokens)
    assert suggestion == {"value": "OC-442", "box": invoice["box"]}
    assert number_role_conflict("02/06/2026", date["box"], competing) == "invoice_number_is_date"
    assert number_role_conflict("OC-442", po["box"], competing) == "invoice_number_is_purchase_order"
    assert number_role_conflict("OC-442", invoice["box"], competing) is None
    assert localized_number_evidence([t for t in tokens if t is not invoice])[0] is None


def test_localized_recovery_abstains_on_competing_labels_fiscal_folio_and_right_edge():
    first = [token("Factura N°:", 20, 100), token("A-404", 105, 153)]
    second = [token("Folio:", 20, 62, 110), token("B-410", 68, 120, 110)]
    assert localized_number_evidence(first + second)[0] is None
    assert localized_number_evidence([token("Folio fiscal:", 20, 130), token("A-404", 136, 190)])[0] is None
    edge = [token("Número de factura:", 560, 690), token("A-40", 695, 752)]
    assert localized_number_evidence(edge)[0] is None


def test_served_worker_keeps_role_conflicts_blank(monkeypatch):
    token_value = "synthetic-number-role-test-token"
    monkeypatch.setenv("OPERIA_API_TOKEN", token_value)
    monkeypatch.setenv("OPERIA_WORKERS", "1")
    monkeypatch.setenv("OPERIA_REVIEW_NUMBER_HEADER", "1")
    monkeypatch.setenv("OPERIA_REVIEW_NUMBER_LABEL", "1")
    monkeypatch.setenv("OPERIA_REVIEW_NUMBER_AGREEMENT", "1")
    with TestClient(create_app()) as client:
        for scenario, index, reason in (
            ("date_only", 1, "invoice_number_is_date"),
            ("purchase_order_only", 1, "invoice_number_is_purchase_order"),
            ("purchase_order_only", 11, "invoice_number_is_reference_label"),
        ):
            data, _, _, _ = fixture(scenario, index)
            response = client.post("/v1/extract?route=ocr", content=data, headers={
                "Authorization": f"Bearer {token_value}", "Content-Type": "image/png",
            })
            assert response.status_code == 200
            number = response.json()["fields"]["invoice_number"]
            assert number["value"] is None and number["evidence_box"] is None
            assert number["abstention_reason"] == reason

        for language in ("es", "pt"):
            data, truth = synthetic(language, "metadata_grid", 1)
            response = client.post("/v1/extract?route=ocr", content=data, headers={
                "Authorization": f"Bearer {token_value}", "Content-Type": "image/png",
            })
            assert response.status_code == 200
            number = response.json()["fields"]["invoice_number"]
            assert number["value"] == truth["number"]
            assert number["state"] == "review_required"
            assert overlap(number["evidence_box"], truth["box"])
