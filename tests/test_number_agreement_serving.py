from fastapi.testclient import TestClient

from operia.invoice_layout_benchmark import Layout, fixture
from operia.pilot import overlap
from operia.serving.api import create_app
from operia.serving.contracts import InvoiceFields


def test_local_number_trial_returns_grounded_invoice_number_for_review(monkeypatch):
    pdf, expected = fixture(Layout(number="Invoice #"), 0)
    token = "local-number-agreement-test-token"
    monkeypatch.setenv("OPERIA_API_TOKEN", token)
    monkeypatch.setenv("OPERIA_WORKERS", "1")
    monkeypatch.delenv("OPERIA_SHADOW", raising=False)
    monkeypatch.delenv("OPERIA_REVIEW_DATE_REREAD", raising=False)

    def extract():
        with TestClient(create_app()) as client:
            response = client.post("/v1/extract", content=pdf, headers={
                "Authorization": f"Bearer {token}", "Content-Type": "application/pdf",
            })
            assert response.status_code == 200, response.text
            return response.json()

    monkeypatch.delenv("OPERIA_REVIEW_NUMBER_AGREEMENT", raising=False)
    baseline = extract()
    assert baseline["fields"]["invoice_number"]["value"] is None

    monkeypatch.setenv("OPERIA_REVIEW_NUMBER_AGREEMENT", "1")
    trial = extract()
    number = InvoiceFields.model_validate(trial["fields"]).invoice_number
    value, box = expected["invoice_number"]
    assert number.value == value and overlap(number.evidence_box, box)
    assert trial["review_required"] and number.state == "review_required"
    assert number.confidence is None and number.decision_source == "rule"
    assert {key: item for key, item in trial["fields"].items() if key != "invoice_number"} == {
        key: item for key, item in baseline["fields"].items() if key != "invoice_number"
    }
