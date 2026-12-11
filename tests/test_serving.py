import asyncio
import importlib.util
import json
import os
import signal
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from operia.invoice_io import pdf_page
from operia.serving import registry
from operia.serving.api import LIMIT, create_app
from operia.serving.process import Slot
from operia.serving.registry import release
from operia.session12_fixtures import digital, scanned

# Test-only token. Startup is fail-closed without explicit runtime credentials.
TOKEN = "local-integration-token-example"
HEADERS = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/pdf"}


@pytest.fixture(scope="module")
def client():
    with pytest.MonkeyPatch.context() as monkey:
        monkey.setenv("OPERIA_API_TOKEN", TOKEN)
        monkey.setenv("OPERIA_WORKERS", "1")
        monkey.delenv("OPERIA_SHADOW", raising=False)
        with TestClient(create_app()) as live:
            yield live


def test_startup_requires_token(monkeypatch):
    monkeypatch.delenv("OPERIA_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="OPERIA_API_TOKEN"):
        with TestClient(create_app()):
            pass


def test_public_endpoints_and_unauthorized_upload(client):
    assert client.get("/health").status_code == client.get("/ready").status_code == 200
    assert client.get("/v1/models").status_code == 401
    assert client.get("/metrics").status_code == 401
    assert client.post("/v1/extract", content=b"private").status_code == 401
    assert client.get("/v1/models", headers=HEADERS).json()["real_validation"] == "pending"
    assert client.get("/openapi.json").json()["paths"]["/v1/extract"]["post"]["requestBody"]["required"]


def test_real_ocr_reproducible(client):
    data = digital()
    first, second = [client.post("/v1/extract", headers=HEADERS, content=data) for _ in range(2)]
    assert first.status_code == second.status_code == 200
    assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]
    output = first.json()
    assert output.pop("request_id") != second.json()["request_id"]
    assert output == {key: val for key, val in second.json().items() if key != "request_id"}
    assert output["engine"] == "tesseract" and output["review_required"] is True
    assert len(output["fields"]) == 7
    assert output["fields"]["total"]["value"] == "27.00"
    assert output["fields"]["total"]["evidence_box"]
    assert set(output["fields"]["total"]) == {
        "value", "evidence_box", "model_version", "confidence", "confidence_kind",
        "decision_source", "engine", "state", "abstention_reason",
    }
    assert all(row["state"] in {"review_required", "abstained"} for row in output["fields"].values())
    assert not {"ocr_text", "candidates", "shadow"} & output.keys()


def test_scanned_and_native_routes(client, monkeypatch):
    assert client.post("/v1/extract?route=native", content=digital(), headers=HEADERS).status_code == 422
    monkeypatch.setenv("OPERIA_EXPERIMENTAL_NATIVE", "1")
    doc = digital()
    native = client.post("/v1/extract?route=native", content=doc, headers=HEADERS)
    assert native.status_code == 200 and native.json()["engine"] == "pdf_native"
    raster = scanned(doc)
    assert client.post("/v1/extract?route=native", content=raster, headers=HEADERS).status_code == 422
    assert client.post("/v1/extract?shadow=true", content=raster, headers=HEADERS).json()["engine"] == "tesseract"


def test_png_uses_the_real_pipeline(client):
    image = BytesIO()
    with pdf_page(digital()) as (page, _, _):
        page.save(image, "PNG")
    response = client.post("/v1/extract", content=image.getvalue(),
                           headers={**HEADERS, "Content-Type": "image/png"})
    assert response.status_code == 200
    assert response.json()["document_kind"] == "image"
    assert response.json()["fields"]["total"]["value"] == "27.00"


def test_registry_rejects_artifact_mismatch(tmp_path, monkeypatch):
    model = release()
    version = model["version"]
    model["sha256"][registry.ARTIFACTS[0]] = "0" * 64
    (tmp_path / f"{version}.json").write_text(json.dumps(model))
    monkeypatch.setattr(registry, "REGISTRY", tmp_path)
    with pytest.raises(ValueError, match="integrity check failed"):
        release(version)


def test_invalid_inputs_and_limits(client):
    for payload in (b"%PDF-corrupt", b"private trace", digital(second=True)):
        response = client.post("/v1/extract", content=payload, headers=HEADERS)
        assert response.status_code == 422
        assert "private trace" not in response.text
    image = BytesIO()
    Image.new("1", (6000, 4000)).save(image, "PNG")
    assert client.post("/v1/extract", content=image.getvalue(), headers=HEADERS).status_code == 422
    oversize = client.post("/v1/extract", content=b"a", headers={**HEADERS, "Content-Length": str(LIMIT+1)})
    assert oversize.status_code == 413
    streamed = client.post("/v1/extract", content=iter([b"a" * LIMIT, b"a"]), headers=HEADERS)
    assert streamed.status_code == 413
    assert client.post("/v1/extract?route=private", content=b"x", headers=HEADERS).json() == {
        "detail": "Invalid request parameters"
    }


def test_worker_deadline_and_restart():
    async def check():
        slot = Slot("primary", release()["version"])
        await slot.start()
        pid = slot.process.pid
        try:
            os.kill(pid, signal.SIGSTOP)
            with pytest.raises(TimeoutError):
                await slot.call("ocr", digital(), 0.1)
            await slot.close()
            assert not slot.ready
            reply = await slot.call("ocr", digital(), 10)
            assert reply["status"] == "ok"
            assert slot.process.pid != pid
        finally:
            await slot.close()
    asyncio.run(check())


def test_lean_environment_if_requested():
    if os.getenv("OPERIA_VERIFY_LEAN") == "1":
        assert all(importlib.util.find_spec(name) is None for name in ("torch", "transformers", "paddleocr"))


def test_preview_uses_oriented_single_page_raster(client):
    image = Image.new("RGB", (160, 80), "white")
    exif = image.getexif()
    exif[274] = 6
    encoded = BytesIO()
    image.save(encoded, "JPEG", exif=exif)
    response = client.post("/v1/preview", content=encoded.getvalue(), headers=HEADERS)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert Image.open(BytesIO(response.content)).size == (80, 160)
    assert client.post("/v1/preview", content=digital(second=True), headers=HEADERS).status_code == 422
