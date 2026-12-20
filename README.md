# Operia Lens

Operia Lens is a CPU-only invoice review application by **Operia Dev**. It extracts seven fields from single-page documents and shows the location of each answer so a reviewer can verify it before export. The demonstrable release accepts PDF, PNG, JPEG and TIFF and includes two synthetic PDF examples.

![Operia Lens review of a synthetic invoice, with the total highlighted and supplier abstention visible](reports/session14/screenshots/review.png)

## Public landing page

The Spanish landing page at `/` uses a fictional invoice, with no OCR requests or uploads. The review workspace at `/review` and the API require authentication. See the [brand guide](BRAND.md).

The canonical URL is `https://lens.operia.website`. When deploying behind HTTPS, set `OPERIA_WEB_ORIGIN=https://lens.operia.website`, forward the web service only, and keep the backend private.

## Run the demo

Create a root `.env` from [the Compose example](.env.example). Generate a server token with at least 24 ASCII characters and a separate web password with at least 16 characters. The example below keeps the defaults for both ports.

```sh
docker compose up --build --wait
```

Open `http://127.0.0.1:3001/review` and sign in as `reviewer` with the web password. Choose **Digital PDF**, then **Extract fields**. Select **Total** to inspect its evidence, verify all seven fields including the blank supplier, confirm the review, and export JSON or CSV. FastAPI listens separately on port 3000. For a host-only setup or to reproduce browser validation, follow the [session 14 runbook](reports/session14/README.md).

### Invoice number demo

Start Compose with `OPERIA_REVIEW_NUMBER_LABEL=1 OPERIA_REVIEW_NUMBER_HEADER=1 docker compose up --build --wait` and open `http://127.0.0.1:3001/review?numberEdgeReview=1`. The workspace has synthetic examples for a recoverable number, a crop, and a complete number near the edge. The [demo and regression runbook](reports/ml_v4/invoice_number_demo.md) includes automatic checks that use the real OCR worker.

Enable the opt-in DANFE and DANFSe pilot with `OPERIA_REVIEW_NUMBER_BRAZIL=1 docker compose up --build --wait`. The API exposes the active setting as `number_brazil_recovery` on `/ready`. A recovered value carries image evidence and requires review in the existing invoice-number field. See the [Brazilian pilot validation](reports/ml_v4/invoice_number_brazil_worker.md).

The Brazilian pilot includes a second confirmation for degraded JPEGs. Set `OPERIA_REVIEW_NUMBER_BRAZIL_JPEG=0` to compare against the earlier pilot behavior. [JPEG validation](reports/ml_v4/invoice_number_brazil_jpeg.md)

## Architecture

```mermaid
flowchart LR
    Browser["Next.js review workspace"] --> Route["Authenticated Route Handlers"]
    Route --> API["FastAPI · bounded workers"]
    API --> OCR["Tesseract and frozen logistic hybrid"]
    API --> Raster["Shared evidence raster"]
    Raster --> Browser
    OCR --> Browser
    Browser --> Export["Server-validated review export"]
```

The extract route always requests OCR. The preview and extraction workers use the same PDF rendering or oriented image frame. The raster is shown with its true aspect ratio and evidence is expressed in normalized 760 × 510 coordinates. A corrected value retains the original answer in a separate record and has no inherited evidence. A reviewer explicitly verifies every field before the server can return an export.

## Evidence behind the design

Session 11 generated **5,000 synthetic images** from 1,000 originals. Tesseract processed a preregistered **570-image cohort** across training, validation and test. Its family-separated independent test contained 120 synthetic pages. The retrained hybrid achieved **76.58% micro evidence F1**, **90.10% evidence precision** and **66.59% evidence recall**, with **31 of 120** invoices exact. The original hybrid achieved 74.26% micro evidence F1. XGBoost improved precision to 91.55% while reducing evidence recall to 63.41%. [Independent assessment](reports/session11/README.md)

The project progressed from deterministic extraction to supervised candidate ranking, tree ensembles, neural rankers, LayoutLM embeddings and fine-tuning, and multimodal recovery. The logistic hybrid preserves the explicit rules and abstains on uncertain candidates. It fit the CPU serving budget and was the strongest micro evidence F1 option in the frozen independent comparison. Models that rank OCR candidates still depend on OCR finding the evidence. [Technical case study](reports/session14/CASE_STUDY.md)

In a separate local synthetic API load test with two concurrent clients, throughput was **3.35 completed extractions/s** and successful-request p95 was **687 ms**. At four clients, ten of twelve requests received HTTP 503 under the two-worker limit. These measurements describe a bounded synthetic CPU run. [Session 13 benchmark](reports/session13/README.md)

## Privacy and limitations

The application holds the selected document and working review in memory. It does not keep document uploads, and the downloadable files are created only after an explicit review. The service token stays server-side and the browser routes do not expose metrics. Use local credentials and loopback for this demo. A shared deployment would need TLS and deployment authentication. The application does not make financial decisions.

**Evaluation on authorized real invoices is pending.** The independent figures above apply to synthetic documents. Low-quality images and novel layouts can cause recognition failures or incorrect evidence and the interface always requires human review. [Model card](reports/session13/MODEL_CARD.md) · [Real-invoice protocol](reports/session12/PROTOCOL.md)

[Desktop review](reports/session14/screenshots/review.png) · [Mobile review](reports/session14/screenshots/mobile.png) · [Notebooks](notebooks/) · [Session 14 acceptance](reports/session14/README.md) · [Demo script and interview prompts](reports/session14/CASE_STUDY.md#demonstration)

## Research archive

## Reproduce the reconstruction

Use Python 3.12, uv, Tesseract with the English language data, and DejaVu Core fonts. The reference environment used Python 3.12.14 and Tesseract 5.5.0. On Debian-compatible systems the OS dependencies are provided by `tesseract-ocr`, `tesseract-ocr-eng`, and `fonts-dejavu-core`. See the [font license](reports/font-license.txt) and [runtime checksums](reports/runtime-sha256.txt). The font path in `operia/dataset.py` matches this configuration.

Run from the repository root:

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python -m operia.notebooks
```

The command executes the four notebooks in order and writes the executed copies under `notebooks/`. PNGs and their generated manifests go under `data/`. Published benchmark outputs and candidate labels are under `reports/`. CPU timings vary by host and concurrency. The source images are grayscale, so original and grayscale preprocessing have equivalent input pixels.

| Session | Notebook | Results and evidence |
| --- | --- | --- |
| 1 | [Invoice EDA](notebooks/01_invoice_eda.ipynb) | [Quality measures](reports/image_quality.json), [baseline manifest](reports/baseline_manifest.json) |
| 2 | [OCR baseline](notebooks/02_ocr_baseline.ipynb) | [Summary](reports/ocr.json), [144 OCR runs](reports/ocr_runs.json) |
| 3 | [Field extraction](notebooks/03_field_extraction.ipynb) | [Metrics](reports/extraction.json), [candidate decisions](reports/extraction_runs.json) |
| 4 | [Dataset engineering](notebooks/04_dataset_engineering.ipynb) | [Family registry](reports/families.json), [recall and error counts](reports/pilot.json), [audit sheet](reports/pilot_audit.png), compressed manifest and candidate export |

The OCR uses the original image for the extraction baseline. CER and WER collapse whitespace and preserve OCR reading order, so reversed column order contributes to the edit distances. With blurred invoices the measured CER was 74.55% with the original image and 79.71% after Otsu. The reconstructed OCR extraction F1 was 36.36% for text and 79.14% with geometry. Both reference-input F1 scores were 100%. The historical extraction F1 values of 99.60% and 99.00%, and the five historical spatial abstentions, refer to earlier runs.

## Pilot and supervised learning handoff

The pilot has 100 originals and five variants per original. It uses 18 training families and six validation families. Six test families are reserved. The four degraded profiles are shadow plus noise, rotation, perspective, and blur plus downsampling and JPEG compression. Images are stored as PNG, including the result of the JPEG round trip. Ground truth comes from the renderer, with boxes mapped through the same geometric transforms as the image.

`reports/pilot_candidates.json.gz` contains one record per image, with OCR tokens, labeled candidates and deterministic extraction decisions. Join it to `reports/pilot_manifest.json.gz` by image ID. A candidate is positive if its field and normalized value match a reference and its box has at least 0.35 intersection over union with a valid reference region. A field can have multiple positives. Null references are excluded from recall and counted separately. The filtering stage applies extraction validity and label priority, while competing values can survive filtering and cause selection to abstain. An oracle run on rendered tokens distinguishes upstream OCR misses from proposal failures. Image hashes, family membership and invoice IDs are checked across splits.

For feature engineering, use OCR confidence, normalized box positions and label distance as inputs. Keep ground truth values, evidence overlap and candidate labels on the evaluation side of the pipeline. Start by inspecting one correctly retained candidate and one lost candidate in each validation degradation. Record a prediction about the cause before inspecting the OCR tokens and rejection logs. Use the reserved families only when a held-out test is approved. The 1,000-original target and model training remain outside this pilot.

The pilot recovered 2,418 of 3,410 scorable fields before filtering (70.91%) and 1,931 after filtering (56.63%). Validation recall was 69.64% before filtering and 50.66% after. The audit sheet was visually reviewed on one sample per active family. It includes examples of transformed boxes, repeated evidence, and ambiguous totals without a positive box. The automated checks covered all 536 PNG hashes. OCR misses were the largest loss category (966 fields), followed by filtering (487), candidate proposals (26), and selection (3). There were no detected generation errors among scorable fields.

## Session 4.1

See the [experimental audit and comparison](reports/session41/README.md) for the frozen replay, version-two dataset, and candidate features.

## Session 5

See the [JPEG study and supervised feature preparation](reports/session05/README.md) and the [executed feature engineering notebook](notebooks/05_feature_engineering.ipynb).

## Session 6

See the [first supervised model experiment](reports/session06/README.md) and the [logistic regression notebook](notebooks/06_logistic_regression.ipynb).

## Session 6.1

See the [advanced ranking and hybrid comparison](reports/session06b/README.md) and the [executed ranking notebook](notebooks/06b_advanced_features_and_ranking.ipynb).

## Session 7

See the [CPU tree experiment and PyTorch handoff](reports/session07/README.md) and the [executed tree notebook](notebooks/07_tree_based_models.ipynb).

## Session 8

See the [CPU deep learning experiment and Transformer handoff](reports/session08/README.md) and the [executed PyTorch notebook](notebooks/08_deep_learning_pytorch.ipynb).

## Session 9

See the [LayoutLM provenance, embedding protocol and status](reports/session09/README.md) and the [executed Transformer notebook](notebooks/09_transformers_document_intelligence.ipynb).

## Session 9.1

See the [matched manual control and CPU adaptation study](reports/session09b/README.md) and the [fine-tuning and PEFT notebook](notebooks/09b_fine_tuning_and_peft.ipynb).

## Session 10

See the [multimodal candidate recovery report](reports/session10/README.md) and the [executed extraction notebook](notebooks/10_multimodal_document_extraction.ipynb).

## Session 11

See the [V3 and independent evaluation report](reports/session11/README.md) and the [executed generalization notebook](notebooks/11_dataset_scaling_and_generalization.ipynb).

- [Session 12 — Real invoices, PDF and domain shift](reports/session12/README.md)

- [Session 13 — API, Docker and MLOps](reports/session13/README.md)

## Vercel + Supabase production mode

The web deployment uses `OPERIA_OCR=embedded` and build-time `NEXT_PUBLIC_UPLOAD_MIB=4`.
PDFium and Sharp render a single page. Tesseract.js uses packaged English weights and
a separate labeled-line parser (`tesseract-en-rules-v1`). This mode does not run
the Python logistic model or inherit its evaluation scores. Verify every value.
Documents stay in the request processing path. Supabase receives only an HMAC proof
and operation name, and tracks last access and request counts.

Apply the migration in `supabase/migrations`. Set server-only `SUPABASE_URL`,
`SUPABASE_PUBLISHABLE_KEY` and a random secret `OPERIA_API_TOKEN` in production.
Each reviewer uses HTTP Basic over HTTPS with username `reviewer` and a separate
random 32-byte base64url password without padding. The private registry stores
SHA-256 of the lowercase hex HMAC-SHA256 of `lens-access:` plus that password,
keyed by the UTF-8 API token. Disable a reviewer by setting their enabled flag to false.
Rotating the API token requires reprovisioning access and invalidates outstanding exports.

From web, run `npm ci && NEXT_PUBLIC_UPLOAD_MIB=4 npm run build && node tests/embedded.mjs`
to check the standalone deployment with synthetic invoices and a local RPC double.
