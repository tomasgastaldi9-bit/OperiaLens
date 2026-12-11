# Session 14 · Demonstrable product release

Starting point: `33e477e8c30ba24fcbc51d14f498d65c22bedd5f`. The current release integrates the actual frozen hybrid with an authenticated English-language Next.js workspace.

## Local setup

### Compose

Use root [`.env.example`](../../.env.example) as a template. Set separate values for `OPERIA_API_TOKEN` (at least 24 ASCII characters) and `OPERIA_WEB_PASSWORD` (at least 16 characters). Run `docker compose up --build --wait`. The project binds FastAPI to localhost port 3000 and the web app to localhost port 3001. Both can be changed with the environment file. Log in through the web authentication challenge using the configured user (default `reviewer`). Avoid plain HTTP beyond loopback. On a proxied deployment, set `OPERIA_WEB_ORIGIN` to the exact TLS origin.

Compose syntax and service configuration were verified. During `docker compose --parallel 1 -p operia-session14 up --build -d --wait`, the managed Docker daemon exhausted disk space in its VFS layer while preparing the API build. The attempted Compose project was cleaned up by name. No unrelated containers, volumes or data were removed. The complete browser workflow was verified with production Next.js and local FastAPI processes instead. The exported Compose stack remains unverified in this environment.

### Host processes

Install Python 3.12, uv, Node 24, npm and Tesseract 5.5.0 with the pinned English data. Generate separate local credentials. Start the API in one terminal at the repository root.

```sh
uv sync --locked --no-default-groups --group serving
export OPERIA_API_TOKEN='<same secure value used by the web server>'
uv run --locked --no-default-groups --group serving python -m uvicorn operia.serving.api:app \
  --host 127.0.0.1 --port 3000 --no-access-log
```

In a separate terminal, set `OPERIA_API_TOKEN`, `OPERIA_WEB_PASSWORD` and optionally `OPERIA_WEB_USER`. You may use `web/.env.local` with `npm run dev`. The standalone `npm run start` command expects exported runtime variables, or launch with a Node `--env-file` option. `OPERIA_API_URL` defaults to `http://127.0.0.1:3000`. Never prefix credentials with `NEXT_PUBLIC_`.

```sh
cd web
npm ci
npm run build
npm run start
```

Open `http://127.0.0.1:3001`. The browser tests start their own instances on 3100–3102.

## Request and review behavior

- The Route Handlers authenticate and check browser origin independently before reading any upload. The Next.js page proxy excludes API paths to avoid its default 10 MB buffering behavior. The browser and handlers reject uploads above 15 MiB, including chunked requests without a length header.
- The frontend allows 48 seconds for extraction and 35 for preview. The handler allows 8 seconds for receiving bytes, then 36 seconds for the extraction hop or 23 seconds for the preview hop. This leaves room for backend receipt and the 25-second extraction or 12-second preview job deadline. The handler forwards upstream HTTP status, request ID and `Retry-After` when supplied. An unavailable upstream becomes 503 and a gateway deadline becomes 504.
- The browser maps 400, 401, 408, 413, 415, 422, 503 and 504. It queries readiness on load and after a 503, honors `Retry-After` in seconds or as an HTTP date, and permits at most two manual reattempts per operation. There is no automatic retry. Replacing the file cancels the in-flight request and advances a generation counter.
- The preview endpoint uses the same bounded renderer as OCR and returns a private, uncached JPEG. PDFs are rendered by PDFium with page rotation and crop geometry. Images use EXIF normalization and the TIFF path checks for a single frame. The overlay is positioned inside the displayed image, independent of browser letterboxing. For canonical `(x,y)`, use fractions `x/760` and `y/510` of that image's current width and height.
- Export requires seven explicit verifications, including nulls, plus confirmation. The handler validates the values and verifies a server signature over the preserved original. A modified field loses verification and the corresponding reviewed export row carries no original evidence box. JSON and CSV preserve original values separately. CSV escapes spreadsheet formula prefixes in user text. Metrics remain private.
- The browser retains the current state in memory. The API writes only bounded temporary OCR working files. No permanent document store, automated payment or model changes were introduced. The real-invoice evaluation remains pending.

## Acceptance and verification

| Criterion | Evidence |
| --- | --- |
| Initial state, desktop and mobile review | [Initial](screenshots/workspace.png), [desktop](screenshots/review.png), [mobile](screenshots/mobile.png) |
| Production Next.js → FastAPI → Tesseract | Playwright extracts `27.00` from both digital and scanned PDF fixtures |
| Evidence and zoom | Coordinate assertions at different zoom levels and pixel inspection in the [zoom capture](screenshots/zoom.png) |
| Rotation, EXIF, TIFF | Playwright checks preview orientation for rotated PDF, EXIF JPEG and TIFF; backend rejects multiple pages |
| Abstention, correction, seven-field review, export | Browser checks blank supplier verification, invalidation after editing, hidden inherited evidence, confirmation, signed JSON/CSV and server rejections |
| Upload limits, access and status | Browser checks authenticated access, invalid media, [invalid PDF](screenshots/invalid.png), 15 MiB limit with declared or chunked uploads, and metrics route absence |
| Unavailability, saturation and stale responses | Uses an unavailable API address, occupies the actual worker, waits after 503 and retries, and delays a real OCR response across document replacement |
| Static and existing checks | Lint, TypeScript, production build, 70 Python tests and six Playwright scenarios passed locally |
| Compose runtime | Configuration verified; full stack launch blocked by Docker storage, with the local real-service alternative verified |

To reproduce the test run, install the lean API environment as above, then run `npm ci && npm run lint && npm run typecheck && npm run build` under `web/`. Install Playwright Chromium with `npx playwright install chromium` or set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` to a system Chromium. Run `npm run test:e2e`. Set `OPERIA_CAPTURE_DIR=../reports/session14/screenshots` to regenerate the screenshots. Browser tests use dedicated synthetic-only credentials and actual OCR. The stale-response test delays delivery of a real API result.

[Technical case study](CASE_STUDY.md) · [API model card](../session13/MODEL_CARD.md) · [Synthetic evaluation](../session11/README.md)
