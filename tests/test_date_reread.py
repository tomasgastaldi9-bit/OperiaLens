from PIL import Image

from operia.date_reread import confirmed_date, date_crop
from operia.dataset import SIZE


def test_second_read_requires_agreement_and_preserves_evidence():
    raster = Image.new("L", SIZE, 255)
    expected = ("2026-09-23", [20, 30, 120, 48])
    missing = (None, None)
    assert confirmed_date(missing, expected, raster, read=lambda _: "23-Sep-2026") == (expected, expected[0])
    assert confirmed_date(missing, expected, raster, read=lambda _: "24-Sep-2026") == (missing, "2026-09-24")
    assert confirmed_date(missing, expected, raster, read=lambda _: "09/10/2026") == (missing, None)


def test_existing_date_does_not_trigger_ocr():
    existing = ("2026-09-23", [20, 30, 120, 48])
    assert confirmed_date(existing, ("2026-09-24", existing[1]), None, read=None) == (existing, None)


def test_crop_maps_canonical_coordinates_to_raster_and_clips_padding():
    raster = Image.new("L", (SIZE[0]*2, SIZE[1]*2), 0)
    crop = date_crop(raster, [0, 0, 10, 10])
    assert crop.size == (93, 93)
    assert crop.getpixel((12, 12)) == 0
    assert crop.getpixel((0, 0)) == 255
    assert date_crop(raster, [10, 2, 10, 4]) is None


def test_preserves_correct_serving_dates_on_native_and_ocr_routes():
    from operia.invoice_inference import inference
    from operia.invoice_layout_benchmark import LAYOUTS, fixture
    from operia.pilot import overlap

    pdf, expected = fixture(LAYOUTS["iso_and_due_date"], 0)
    for mode in ("native", "ocr"):
        field = inference(pdf, mode=mode, inspect_text=mode == "native")["fields"]["date"]
        selected = (field["value"], field["evidence_box"])
        assert selected[0] == expected["date"][0]
        assert overlap(selected[1], expected["date"][1])
        assert confirmed_date(selected, (None, None), None, read=None) == (selected, None)


def test_review_worker_option_returns_a_date_with_evidence_for_human_review(monkeypatch):
    from fastapi.testclient import TestClient

    from operia.issue_date_benchmark import reserved_document
    from operia.pilot import overlap
    from operia.serving.api import create_app
    from operia.serving.contracts import InvoiceFields

    pdf, (truth, box) = reserved_document("due_above", 0)
    token = "local-date-reread-test-token"
    monkeypatch.setenv("OPERIA_API_TOKEN", token)
    monkeypatch.setenv("OPERIA_WORKERS", "1")
    monkeypatch.delenv("OPERIA_SHADOW", raising=False)

    def extract():
        with TestClient(create_app()) as client:
            response = client.post("/v1/extract", content=pdf, headers={
                "Authorization": f"Bearer {token}", "Content-Type": "application/pdf",
            })
            assert response.status_code == 200, response.text
            return response.json()

    monkeypatch.delenv("OPERIA_REVIEW_DATE_REREAD", raising=False)
    baseline = extract()
    assert baseline["fields"]["date"]["value"] is None

    monkeypatch.setenv("OPERIA_REVIEW_DATE_REREAD", "1")
    trial = extract()
    date = InvoiceFields.model_validate(trial["fields"]).date
    assert trial["review_required"] and date.state == "review_required"
    assert date.value == truth and overlap(date.evidence_box, box)
    assert date.confidence is None
    assert {k: v for k, v in trial["fields"].items() if k != "date"} == {
        k: v for k, v in baseline["fields"].items() if k != "date"
    }
