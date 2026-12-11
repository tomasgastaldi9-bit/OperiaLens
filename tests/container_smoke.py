"""Build-container smoke probe using a supplied synthetic digital PDF."""
import importlib.util
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep
from urllib.request import Request, urlopen

assert os.getuid() == 10001
assert all(importlib.util.find_spec(name) is None for name in ("torch", "transformers", "paddleocr"))
token = secrets.token_urlsafe(32)
environment = {**os.environ, "OPERIA_API_TOKEN": token, "OPERIA_WORKERS": "1"}
url = "http://127.0.0.1:3000"
command = [sys.executable, "-m", "uvicorn", "operia.serving.api:app",
           "--host", "127.0.0.1", "--port", "3000", "--no-access-log"]
with subprocess.Popen(command, env=environment) as server:
    try:
        deadline = monotonic() + 20
        while monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError("Container API exited before readiness")
            try:
                with urlopen(f"{url}/ready", timeout=1) as response:
                    assert json.load(response)["status"] == "ready"
                break
            except OSError:
                sleep(0.25)
        else:
            raise RuntimeError("Container API readiness deadline exceeded")
        request = Request(f"{url}/v1/extract", data=Path("/run/secrets/smoke_pdf").read_bytes(),
                          headers={"Authorization": f"Bearer {token}", "Content-Type": "application/pdf"})
        with urlopen(request, timeout=15) as response:
            result = json.load(response)
        assert result["engine"] == "tesseract"
        assert result["fields"]["total"]["value"] == "27.00"
        assert result["review_required"] is True
        assert not {"ocr_text", "candidates"} & result.keys()
        print("Container smoke passed as UID 10001 using real Tesseract")
    finally:
        server.terminate()
        server.wait(timeout=10)
