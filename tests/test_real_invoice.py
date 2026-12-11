from io import BytesIO

import pytest
from PIL import Image

from operia.invoice_inference import inference
from operia.invoice_io import DocumentError, route
from operia.real_evaluation import guardrail, verify_index
from operia.session12_fixtures import digital, scanned


def test_native_and_scanned_routes():
    document = digital()
    native = route(document, ocr=lambda _: pytest.fail("Native route invoked OCR"))
    assert native["engine"] == "pdf_native"
    assert "INV-1001" in native["text"]
    assert all(0 <= t["box"][0] < 760 for t in native["tokens"])
    for data in (scanned(document), digital(overlay=True), digital(sparse=True)):
        assert route(data, ocr=lambda _: {"text": "", "tokens": []})["engine"] == "tesseract"


def test_rejects_corrupt_and_multiple_pages():
    image = Image.new("L", (20, 20))
    content = BytesIO()
    image.save(content, "TIFF", save_all=True, append_images=[Image.new("L", (21, 20), 255)])
    for data in (b"%PDF-broken", b"not a document", digital(second=True), content.getvalue()):
        with pytest.raises(DocumentError):
            route(data)


def test_review_contract_is_enforced():
    result = inference(digital())
    assert result["fields"]["total"]["value"] == "27.00"
    assert result["fields"]["total"]["evidence_box"]
    assert result["shadow"] is None
    assert "review" in str(result["fields"]["total"]).lower()


def test_guardrail_requires_support_and_uncertainty():
    assert not guardrail(dict(evidence_tp=20, accepted_answers=20, null_slots=20), 10, 10)["targets_demonstrated"]
    assert guardrail(dict(evidence_tp=100, accepted_answers=100, null_slots=100), 10, 10)["targets_demonstrated"]


def test_duplicate_and_family_leakage():
    development = dict(id="a", split="development", language="en", currency="USD",
                       supplier_group="s1", family_group="f1", original_group="o1",
                       duplicate_group="g1", sha256="1", perceptual_hash="0")
    held = dict(development, id="b", split="test", supplier_group="s2", family_group="f2",
                original_group="o2", duplicate_group="g2", sha256="2")
    with pytest.raises(ValueError, match="Near duplicate"):
        verify_index([development, held], set())
    verify_index([development, held], {("a", "b")})
    with pytest.raises(ValueError, match="crosses a partition"):
        verify_index([development, dict(held, family_group="f1")], {("a", "b")})
