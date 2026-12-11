# Session 12 — Real invoices, PDF and domain shift

## Evidence and limits

The provenance review admitted zero real invoices. The reviewed sources either lacked verifiable document permissions or contained a different document type. The real development and test results are pending. This includes real CER/WER, evidence precision, null-field error, latency and the magnitude of the shift from synthetic to real documents. The independent synthetic evaluation from Session 11 remains intact.

The fixture is one authored synthetic invoice saved as a digital PDF and a raster PDF. Forced OCR and native extraction use identical digital PDF bytes. The table counts exact values with localized evidence out of seven fields. All paths had supporting candidates for seven of seven fields.

| Frozen model | Digital PDF, native | Digital PDF, forced OCR | Scanned PDF, automatic |
| --- | ---: | ---: | ---: |
| Historical logistic hybrid | 6 | 7 | 7 |
| Retrained logistic hybrid | 5 | 6 | 6 |
| XGBoost | 2 | 6 | 6 |

The retrained hybrid abstained on supplier in all paths and on invoice number only with native text. Since the fixture audit found matching evidence in the proposal pool, these cases occurred at selection. The native token confidence placeholder and native segmentation can change model inputs, and their individual effects remain unmeasured. The PaddleOCR worker ran successfully in shadow mode on the scanned fixture. The timing in the fixture JSON is a single run per path and includes subprocess startup where applicable. Fixture results measure integration behavior and have no statistical power for a real-world comparison.

## Reproduction and private evaluation

Install the CPU dependencies with `uv sync --locked`. PDF handling uses pypdfium2 5.15.2 (Apache-2.0 or BSD-3-Clause for the bindings, with bundled PDFium and third-party notices). ReportLab is used for the synthetic test documents. Tesseract and the optional Paddle runtime keep their existing Session 11 setup.

```bash
uv run --locked pytest -q
uv run --locked python -m operia.session12_fixtures --paddle
uv run --locked python -m operia.real_evaluation private/index.json private/invoices private/development.json --phase development
```

The private index contains `documents` with partition and provenance metadata and an `annotation` pointer per row. Keep each reference in a separate file and place all local files and outputs below the ignored `private/` directory. The combined index row and annotation follow `annotation.schema.json`. Optional `adjudications` record IDs `a` and `b`, resolution `distinct_documents`, and reviewer. For exact duplicates, family overlap and matching original IDs across partitions, fix the split itself. The evaluators retain results and error witnesses locally.

Before accessing held-out annotations, publish `reports/session12/open_policy.json` with `chosen_on` set to `development`, the protocol SHA-256, the development policy `threshold` (JSON null means the frozen baseline), `manual_review` set to true, and the SHA-256 map `files` required by `test_policy`. Verify the remote SHA and pass it with `--phase test --seal <verified-sha>`. This session did not create an opening policy. Evaluate the out-of-distribution partition separately with `--phase ood`. Use `--paddle` for an optional paired shadow comparison. Cross-engine scores are not compared.

## Domain-shift analysis plan

Evaluate the two logistic hybrids and XGBoost on common documents. Keep paired native-versus-OCR metrics confined to PDFs with an eligible digital text layer. Report slices by supplier, family, document kind, route, field and legibility. For synthetic-versus-real summaries, describe the respective vendor, template, legibility and format mixes before comparing rates. A native layer can be internally coherent yet differ from the visible page. OCR can miss visually legible text, particularly on poor scans. Both hypotheses require review against independently annotated pages.

An exact value with missing evidence points to association. A candidate with correct value and evidence that loses or is rejected points to selection. Correct text without a matching proposal points to normalization or candidate generation. The remaining cases require visual review to separate segmentation, recognition and illegibility. The evaluator reports these as diagnostic witnesses.

## API and interface recommendation

Use Tesseract plus the Session 11 retrained logistic hybrid as the reference for the API and review interface. Keep the PDF-native route available for paired evaluation, with Tesseract as the route for scanned PDFs and images. Keep PaddleOCR in opt-in shadow mode. The contract is available through `operia.invoice_inference.inference`; use field value, evidence, engine, version, score, review state and abstention reason. Treat scores as uncalibrated. A public interface should return the field results and omit internal text and candidate traces. Keep human review mandatory and show the corresponding evidence crop. Keep the real test sealed until the cohort and policy meet the protocol requirements.
