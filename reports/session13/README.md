# Session 13 — Model serving and MLOps

Operia Lens serves the frozen Session 11 logistic hybrid with Tesseract, including digital PDFs. The API always requires a person to review results. Real-invoice validation remains pending and the independent synthetic test was left sealed for this session.

## Run locally

Use Docker Engine with Compose. Generate a local bearer token and keep it out of source control.

```sh
export OPERIA_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose up --build
```

The service binds to loopback at port 3000. Swagger UI is available at `/docs`, with the OpenAPI schema at `/openapi.json`. The readiness check returns 503 if the service has no live primary workers. Uvicorn's default single server process manages two model supervisors. Changes to the model version, token, CORS origins or worker count should use a controlled restart.

Run without Docker on Linux using Python 3.12 and Tesseract 5.5.0, with the exact English traineddata hash from the registry.

```sh
uv sync --locked --no-default-groups --group serving
uv run --locked --no-default-groups --group serving python -m uvicorn operia.serving.api:app \
  --host 127.0.0.1 --port 3000 --no-access-log --limit-concurrency 16
```

The container build pins the Python base image, Tesseract packages and Python wheels. The optional BuildKit secret `proxy_ca` supplies a trusted certificate bundle for proxied builds. No weights are downloaded at startup. The primary image contains only the serving modules, the code they share with research, and the active artifacts. Research and test dependencies are opt-in in the production installation.

## Isolation, access and privacy

Requests use a raw file body. The API authenticates before reading it, limits uploads to 15 MiB and eight seconds, and admits only as many active uploads as there are inference slots. A saturated server returns 503 and advises retry after one second. The service checks file contents separately from the claimed media type. It accepts single-page PNG, JPEG, TIFF and PDF within its processing limits.

Each warmed supervisor forks a child per document on Linux. The child handles decoding, rendering, OCR and inference with a 1.5 GiB address-space limit, 20 CPU-second soft limit and limits on file size, descriptors and core dumps. The API enforces a 25-second wall deadline for the entire processing group and replaces a failed slot. Compose sets aggregate CPU, memory, process and temporary storage limits and drops capabilities. Run behind a TLS-terminating authenticated gateway with rate limits for any shared deployment. Keep the root filesystem read-only and use a dedicated deployment without unrelated credentials or mounts. Process-level resource limits bound resource use and the container supplies an additional security boundary.

There is no document store. Temporary raster files live in per-job directories cleaned by the supervisor or the API after killing a process group. Logs include generated request IDs, status and latency. Access logs are disabled in the commands above. Private text, candidates and diagnostics remain excluded from public extraction responses. The authenticated metrics endpoint exposes process-local aggregates. Keep metrics private as well. CORS is disabled by default and can be enabled with comma-separated explicit origins in `OPERIA_CORS_ORIGINS`.

Enable `OPERIA_EXPERIMENTAL_NATIVE=1` for controlled PDF-native experiments via `?route=native`. Primary requests default to Tesseract. To use PaddleOCR locally, prepare the separate `runtimes/paddle/.venv` and local, verified Session 10 assets using the archived instructions. Run the Linux host service with `OPERIA_SHADOW=1` and opt in via `?shadow=true`. Only one shadow job can run at a time. It has its own process group, 4 GiB address-space cap and 30-second deadline. The primary response is returned independently. Shadow results contribute counts of successful, busy or failed runs to private metrics. The primary Docker image omits PaddleOCR and its assets. [Paddle setup](../session10/README.md).

## Release and rollback

The trusted registry in `registry/` declares the artifact hashes and compatible contract. Startup verifies weights, transformer, policy, OCR settings, Tesseract executable version and the English weights before marking a worker ready. Only load joblib from trusted releases. Hash checking verifies integrity against the checked-in manifest.

Use immutable image tags or digests for promoted releases, pin the expected version with `OPERIA_MODEL_VERSION`, and record the image digest and Git SHA. Locally, `python -m operia.serving.registry verify logistic-v3.1` verifies the bundle. `python -m operia.serving.registry activate logistic-v3.1` atomically updates the local default pointer after verification. Rebuild or restart to apply the change. For rollback, redeploy the previous verified image digest with its matching version and wait for `/ready`. This is the first registered serving release, so there is no older compatible serving image to roll back to yet. Promotion of a future bundle requires a reviewed Git revision and a rebuilt image containing the matching frozen artifacts.

## Verify and reproduce

```sh
export UV_PROJECT_ENVIRONMENT=/tmp/operia-serving-tests
OPERIA_VERIFY_LEAN=1 uv run --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py
uv run --locked --no-default-groups --group serving-test python -m reports.session13.benchmark \
  --output reports/session13/benchmark.json
```

Run the benchmark against a dedicated instance to keep the process-local counters isolated. The load test uses two renderings of one synthetic invoice, two warmup requests and 12 requests per concurrency level. It intentionally tests admission control above the configured capacity. Report client percentiles for successful calls, all response counts, and accepted requests per second. Server request latency includes rejected requests, so it is a different population from the successful client latency. OCR time includes its process startup. Worker peak RSS is a maximum for a process or child, not aggregate container memory.

Coverage, abstentions, uncalibrated score histograms and latency can signal distribution changes. They do not measure precision, recall or evidence accuracy on new data. Establish reference labels and compare populations before making a claim about supervised performance.

[Model card](MODEL_CARD.md) · [Next.js integration](NEXTJS.md) · [Notebook](../../notebooks/13_mlops_and_model_serving.ipynb) · [Benchmark artifact](benchmark.json)

## Measured synthetic load

The HTTP run used a local Linux Uvicorn process with two primary slots on an AMD EPYC host with a two-CPU cgroup quota and an 8 GiB cgroup memory limit. The table excludes the two warmup requests.

| Concurrent clients | HTTP 200 | HTTP 503 | Successful p50 | Successful p95 / p99 | Successful requests/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 0 | 516 ms | 620 / 620 ms | 1.90 |
| 2 | 12 | 0 | 573 ms | 687 / 687 ms | 3.35 |
| 4 | 2 | 10 | 534 ms | 539 / 539 ms | 3.69 |

The four-client run hit the two-slot limit. Its latency percentiles describe two successes and the short-burst throughput is unstable. Across requests the maximum observed worker RSS was about 109 MiB. Median OCR and model-side processing took 491 ms and 18 ms respectively. The run produced 168 reviewed answers and 28 abstentions across 28 successful calls including warmup. The chosen fixture produced rule answers, so it did not exercise the model-score histogram. It does not establish real-invoice coverage.

In a separate local Paddle probe on the same synthetic PDF, the primary response returned in 0.78 seconds and the shadow completion was observed after approximately 8.9 seconds. This measures one run with its isolated Paddle environment.

### Container smoke command

Generate only the authored fixture for this smoke test. The build mounts the fixture and probe temporarily and runs the probe as UID 10001 using the production dependencies.

```sh
uv run --locked --no-default-groups --group serving-test python -c \
  'from pathlib import Path; from operia.session12_fixtures import digital; Path("/tmp/operia-smoke.pdf").write_bytes(digital())'
docker build --secret id=smoke_script,src=tests/container_smoke.py \
  --secret id=smoke_pdf,src=/tmp/operia-smoke.pdf -t operia-lens:session13 .
```

The build-container smoke passed with real OCR, the expected `27.00` total and mandatory review. It confirmed UID 10001 and the absence of PyTorch, Transformers and PaddleOCR. The local image ID was `sha256:912d3b717e59ba415f1d559cf87324cdab4b7c63d0cfd585b44f38330e15b1ef`. A separate run of the exported image was blocked by the Cloud daemon's VFS writable-layer allocation running out of disk. Compose configuration was validated. The load timings above come from a host process, and the build-container probe covers the image's runtime and artifacts.
