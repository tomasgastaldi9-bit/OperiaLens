"""Linux worker supervisor. Only job children parse untrusted documents."""
import base64
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
from io import BytesIO
from pathlib import Path


def send(value):
    print(json.dumps(value, allow_nan=False), flush=True)


def rss():
    return max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def execute(role, mode, data, version):
    from operia.invoice_io import DocumentError
    from operia.invoice_inference import inference, shadow
    try:
        if mode == "preview":
            from operia.invoice_io import image_page, pdf_page
            if data.startswith(b"%PDF-"):
                with pdf_page(data, inspect_text=False) as (raster, _, _):
                    image = raster
            else:
                image = image_page(data)
            output = BytesIO()
            image.save(output, format="JPEG", quality=82)
            return {"status": "ok", "preview": base64.b64encode(output.getvalue()).decode("ascii")}
        if role == "shadow":
            from operia.invoice_io import image_page, pdf_page
            if data.startswith(b"%PDF-"):
                with pdf_page(data, inspect_text=False) as (raster, _, _):
                    items, _ = shadow(raster)
            else:
                items, _ = shadow(image_page(data))
            return {"status": "ok", "count": len(items)}
        result = inference(data, model="logistic", mode=mode, inspect_text=mode == "native",
                           date_reread=os.environ.get("OPERIA_REVIEW_DATE_REREAD") == "1",
                           number_agreement=os.environ.get("OPERIA_REVIEW_NUMBER_AGREEMENT") == "1",
                           number_label_review=os.environ.get("OPERIA_REVIEW_NUMBER_LABEL") == "1",
                           number_header_review=os.environ.get("OPERIA_REVIEW_NUMBER_HEADER") == "1",
                           number_brazil_review=os.environ.get("OPERIA_REVIEW_NUMBER_BRAZIL") == "1",
                           number_brazil_jpeg_confirmation=os.environ.get("OPERIA_REVIEW_NUMBER_BRAZIL_JPEG", "1") == "1")
    except DocumentError:
        return {"status": "unavailable" if role == "shadow" else "invalid"}
    if result["route"] is None:
        return {"status": "native_unavailable"}
    return {
        "status": "ok",
        "result": {key: result[key] for key in ("document_kind", "coordinates", "review_required", "fields")},
        "engine": result["route"],
        "version": version,
        "ocr_ms": result["ocr_ms"],
        "inference_ms": max(0, result["primary_latency_ms"] - result["route_ms"]),
        "rss_kib": rss(),
    }


def child(role, mode, data, version, directory):
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (20, 22))
        address_space_mib = 4096 if role == "shadow" else 1536
        resource.setrlimit(resource.RLIMIT_AS, (address_space_mib * 1024**2,) * 2)
        resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2,) * 2)
        resource.setrlimit(resource.RLIMIT_NOFILE, (96, 96))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        tempfile.tempdir = directory
        # The OCR subprocess resolves its own temporary directory.
        os.environ["TMPDIR"] = directory
        send(execute(role, mode, data, version))
    except Exception:
        os._exit(1)
    os._exit(0)


def main(role, version):
    from operia.invoice_io import MAX_BYTES
    from operia.serving.registry import release
    manifest = release(version)
    if role == "primary":
        from operia.invoice_inference import artifacts
        engine = subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0]
        languages = subprocess.check_output(["tesseract", "--list-langs"], text=True).splitlines()
        if engine.split() != ["tesseract", manifest["tesseract_version"]] or "eng" not in languages:
            raise RuntimeError("Unexpected OCR runtime")
        tessdata = Path(languages[0].split('"')[1])
        eng_hash = hashlib.sha256((tessdata / "eng.traineddata").read_bytes()).hexdigest()
        if eng_hash != manifest["tesseract_eng_sha256"]:
            raise RuntimeError("English OCR weights failed integrity check")
        artifacts(manifest["artifact_model"])
    send({"status": "ready"})
    stream = sys.stdin.buffer
    while header := stream.readline(80):
        mode, size = header.split()
        size = int(size)
        if mode not in (b"ocr", b"native", b"preview") or not 0 < size <= MAX_BYTES:
            return
        data = stream.read(size)
        if len(data) != size:
            return
        with tempfile.TemporaryDirectory() as directory:
            pid = os.fork()
            if pid == 0:
                child(role, mode.decode("ascii"), data, version, directory)
            _, status = os.waitpid(pid, 0)
            if status:
                # Restart the entire process group so orphaned OCR helpers are killed.
                return
        del data


if __name__ == "__main__":
    main(*sys.argv[1:])
