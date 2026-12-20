"""Authenticated local invoice extraction API."""
import asyncio
import base64
import json
import logging
import os
from contextlib import asynccontextmanager
from secrets import compare_digest
from time import perf_counter
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import ValidationError
from starlette.requests import ClientDisconnect

from operia.serving.contracts import Extraction, ExtractOptions
from operia.serving.metrics import Metrics
from operia.serving.process import Slot, WorkerError
from operia.serving.registry import release

LIMIT = 15 * 1024**2
MEDIA = ("application/pdf", "image/png", "image/jpeg", "image/tiff", "application/octet-stream")
BEARER = HTTPBearer(auto_error=False)
LOG = logging.getLogger("uvicorn.error")


async def upload(request):
    media = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media not in MEDIA or request.headers.get("content-encoding", "identity").lower() != "identity":
        raise HTTPException(415, "Unsupported upload media type")
    length = request.headers.get("content-length")
    if length is not None and (not length.isascii() or not length.isdigit() or len(length) > 12):
        raise HTTPException(400, "Invalid upload length")
    if length is not None and int(length) > LIMIT:
        raise HTTPException(413, "Upload exceeds size limit")
    data = bytearray()
    try:
        async with asyncio.timeout(8):
            async for chunk in request.stream():
                if len(data) + len(chunk) > LIMIT:
                    raise HTTPException(413, "Upload exceeds size limit")
                data.extend(chunk)
    except TimeoutError as exc:
        raise HTTPException(408, "Upload deadline exceeded") from exc
    except ClientDisconnect as exc:
        raise HTTPException(400, "Upload interrupted") from exc
    if not data:
        raise HTTPException(422, "Empty document")
    return data


def create_app():
    metrics = Metrics()
    available = asyncio.Queue()
    tasks = set()
    slots = []
    shadow = None
    shadow_task = None

    def schedule(coro):
        task = asyncio.create_task(coro)
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return task

    async def recover(slot):
        try:
            await slot.close()
            while True:
                try:
                    await slot.start()
                    available.put_nowait(slot)
                    return
                except (WorkerError, OSError, TimeoutError, ValueError):
                    await asyncio.sleep(2)
        except asyncio.CancelledError:
            raise

    @asynccontextmanager
    async def lifespan(app):
        nonlocal shadow
        token = os.getenv("OPERIA_API_TOKEN", "")
        if len(token) < 24 or not token.isascii():
            raise RuntimeError("Configure OPERIA_API_TOKEN with at least 24 ASCII characters")
        app.state.token = token
        app.state.model = release()
        workers = int(os.getenv("OPERIA_WORKERS", "2"))
        if workers not in (1, 2, 3, 4):
            raise RuntimeError("OPERIA_WORKERS must be between 1 and 4")
        try:
            for _ in range(workers):
                slot = Slot("primary", app.state.model["version"])
                slots.append(slot)
                await slot.start()
                available.put_nowait(slot)
            if os.getenv("OPERIA_SHADOW") == "1":
                shadow = Slot("shadow", app.state.model["version"])
            yield
        finally:
            for task in list(tasks):
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for slot in slots + ([shadow] if shadow else []):
                await slot.close()

    app = FastAPI(title="Operia Lens", version="1.0.0", lifespan=lifespan)
    origins = [item.strip() for item in os.getenv("OPERIA_CORS_ORIGINS", "").split(",") if item.strip()]
    if any(not value.startswith(("https://", "http://")) or "*" in value for value in origins):
        raise RuntimeError("CORS requires explicit HTTP(S) origins")
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["Authorization", "Content-Type"], expose_headers=["X-Request-ID"])

    async def authenticate(request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(BEARER)]):
        supplied = credentials.credentials.encode("utf-8") if credentials else b""
        if not compare_digest(supplied, request.app.state.token.encode("ascii")):
            raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return JSONResponse({"detail": "Invalid request parameters"}, status_code=422)

    @app.middleware("http")
    async def observe(request, call_next):
        request.state.request_id = uuid4().hex
        started = perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        elapsed = (perf_counter() - started) * 1000
        if request.method == "POST" and request.url.path == "/v1/extract":
            metrics.requests[str(response.status_code)] += 1
            metrics.samples["request_ms"].append(elapsed)
            LOG.info(json.dumps(dict(event="extract", request_id=request.state.request_id,
                                     status=response.status_code, latency_ms=round(elapsed, 3))))
        return response

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        count = sum(slot.ready for slot in slots)
        return JSONResponse({"status": "ready" if count else "unavailable", "workers": count,
                             "number_recovery": os.getenv("OPERIA_REVIEW_NUMBER_HEADER") == "1",
                             "number_brazil_recovery": os.getenv("OPERIA_REVIEW_NUMBER_BRAZIL") == "1"},
                            status_code=200 if count else 503)

    @app.get("/v1/models", dependencies=[Depends(authenticate)])
    async def models():
        model = app.state.model
        return {key: model[key] for key in ("id", "version", "engine", "tesseract_version", "contract_version",
                                            "real_validation", "review_required", "limitations", "abstention")}

    @app.get("/metrics", dependencies=[Depends(authenticate)], include_in_schema=False)
    async def diagnostics():
        return metrics.snapshot()

    async def run_shadow(content):
        try:
            result = await shadow.call("ocr", content, 30)
            metrics.shadow[result["status"]] += 1
        except (WorkerError, TimeoutError, OSError, ValueError):
            metrics.shadow["unavailable"] += 1
            await shadow.close()

    @app.post("/v1/preview", response_class=Response, dependencies=[Depends(authenticate)])
    async def preview(request: Request):
        try:
            slot = available.get_nowait()
        except asyncio.QueueEmpty as exc:
            raise HTTPException(503, "No preview slot available", headers={"Retry-After": "1"}) from exc
        replace = False
        try:
            content = await upload(request)
            event = await slot.call("preview", content, 12)
            if event["status"] != "ok":
                raise HTTPException(422, "Document is invalid or unsupported")
            return Response(base64.b64decode(event["preview"], validate=True), media_type="image/jpeg",
                            headers={"Cache-Control": "no-store"})
        except TimeoutError as exc:
            replace = True
            raise HTTPException(504, "Preview deadline exceeded") from exc
        except (WorkerError, OSError, ValueError, KeyError) as exc:
            replace = True
            raise HTTPException(503, "Preview temporarily unavailable") from exc
        except asyncio.CancelledError:
            replace = True
            raise
        finally:
            if replace:
                schedule(recover(slot))
            else:
                available.put_nowait(slot)

    @app.post("/v1/extract", response_model=Extraction, dependencies=[Depends(authenticate)], openapi_extra={
        "requestBody": {"required": True, "content": {
            media: {"schema": {"type": "string", "format": "binary"}} for media in MEDIA
        }}
    })
    async def extract(request: Request, options: Annotated[ExtractOptions, Query()]):
        if options.route == "native" and os.getenv("OPERIA_EXPERIMENTAL_NATIVE") != "1":
            raise HTTPException(422, "Native PDF route is experimental and disabled")
        try:
            slot = available.get_nowait()
        except asyncio.QueueEmpty as exc:
            raise HTTPException(503, "No inference slot available", headers={"Retry-After": "1"}) from exc
        metrics.active += 1
        metrics.peak_active = max(metrics.peak_active, metrics.active)
        replace = False
        try:
            content = await upload(request)
            try:
                event = await slot.call(options.route, content, 25)
                if event["status"] in ("invalid", "native_unavailable"):
                    raise HTTPException(422, "Document is invalid, unsupported, or unsuitable for the selected route")
                body = event["result"]
                body["fields"] = {
                    name: {**value, "model_version": event["version"]} for name, value in body["fields"].items()
                }
                output = Extraction(request_id=request.state.request_id, engine=event["engine"],
                                    model_version=event["version"], **body)
            except TimeoutError as exc:
                replace = True
                raise HTTPException(504, "Processing deadline exceeded") from exc
            except (WorkerError, OSError, ValueError, KeyError, ValidationError) as exc:
                replace = True
                raise HTTPException(503, "Inference temporarily unavailable") from exc
            nonlocal shadow_task
            if options.shadow and shadow:
                if shadow_task is None or shadow_task.done():
                    shadow_task = schedule(run_shadow(content))
                else:
                    metrics.shadow["busy"] += 1
            metrics.observe(output, event)
            return output
        except asyncio.CancelledError:
            replace = True
            raise
        finally:
            metrics.active -= 1
            if replace:
                schedule(recover(slot))
            else:
                available.put_nowait(slot)

    return app


app = create_app()
