# External test of invoice-number agreement

The source is [Hyperbots Synthetic Invoice Extraction](https://huggingface.co/datasets/hyperbots-inc/synthetic-invoice-extraction), revision `d896aa34de210ab5ccd2d2730d417254e8926763`, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Hyperbots authored the synthetic HTML and reference values. The earlier ML V4 experiments used FATURA2 and the Operia generator.

Select six invoices with a purchase order and six without one for each of five layouts. Prioritize identifiers with a zero at the start of a segment, then sort by SHA-256 of document ID. Render the source HTML with script execution and remote requests disabled. Establish the reference box from the exact text range in the published HTML. Evaluate both the original raster and a 55% resize encoded as JPEG at quality 35. Report the two paired conditions individually.

Compare the frozen served extractor with the previously tested agreement rule. Run the rule only on baseline abstentions. A suggestion needs a matching normalized value in the first OCR reading and the crop. Competing supported values lead to abstention. Score exact values and spatial overlap of at least 0.35 IoU. Record new errors, correct suggestions, retained baseline outputs, purchase-order confusions and added OCR time. Set the acceptance criterion before OCR. Enable a local review trial only if at least ten distinct invoices gain a grounded suggestion, with zero new wrong or ungrounded suggestions across both capture conditions. The paired images count once toward that minimum.

The fixture manifest and individual candidates stay local. Published results may include corpus IDs and aggregate counts.

## Reproduce

With the web dependencies installed, Chromium available and Tesseract 5.5.0 with English data, run from the repository root.

```sh
work_dir=private/ml-v4/hyperbots
mkdir -p "$work_dir"
curl -fLsS 'https://huggingface.co/datasets/hyperbots-inc/synthetic-invoice-extraction/resolve/d896aa34de210ab5ccd2d2730d417254e8926763/data/test.jsonl' -o "$work_dir/source.jsonl"
node reports/ml_v4/render_hyperbots.mjs "$work_dir/source.jsonl" "$work_dir/rendered"
OMP_THREAD_LIMIT=1 uv run --locked --no-group research python -m operia.ml_v4_number_external \
  --directory "$work_dir/rendered" --output "$work_dir/results.json"
OMP_THREAD_LIMIT=1 uv run --locked --no-group research --with 'xgboost-cpu==3.4.1' pytest -q \
  tests/test_ml_v4_candidates.py tests/test_ml_v4_models.py tests/test_date_reread.py tests/test_external_header_benchmark.py
```

## Results and local review trial

Each capture condition contains the same 60 invoices. Thirty have a purchase order number and 21 have an invoice number with a segment that starts with zero. Chromium 156.0.8078.79 rendered the HTML. The corpus is synthetic and the degraded condition simulates lower capture quality using resize and JPEG.

| Capture | Grounded baseline answers | Grounded answers with agreement | New wrong values or boxes | OCR recrop median when attempted |
| --- | ---: | ---: | ---: | ---: |
| Original renders | 5/60 | 31/60 | 0 | 197 ms over 35 attempts |
| Degraded copies | 0/60 | 0/60 | 0 | No crop attempted |

The original captures gained 26 grounded answers across 26 distinct invoices. Ten gains were in documents with a purchase order number and eight were in documents with a segment that starts with zero. The two baseline errors on original captures and one on degraded captures were prior answers. The rule only acts on abstentions. The recrop timing includes candidate preparation and localized OCR, and excludes the repeated page OCR used by the benchmark harness to recover route tokens. [Aggregate results](number_external.json)

The result meets the fixed criterion for a local trial. Set `OPERIA_REVIEW_NUMBER_AGREEMENT=1` for the local Python API or its Compose service to enable it. The value and its original-page evidence go through the existing invoice-number field with state `review_required`. The worker defaults to the existing serving policy. The evaluation establishes a gain on new synthetic layouts at original render quality. The degraded copies show that locating a crop is still a bottleneck.

The API test checks the opt-in switch, the leading zeros, the evidence box and the required review state with real Tesseract OCR. A separate check matched the integrated path to the external evaluation on an invoice with a purchase order and leading zeroes, a degraded abstention and a correct baseline answer.

```sh
OMP_THREAD_LIMIT=1 uv run --locked --no-group research --with 'xgboost-cpu==3.4.1' pytest -q \
  tests/test_number_agreement_serving.py tests/test_ml_v4_candidates.py tests/test_ml_v4_models.py \
  tests/test_date_reread.py tests/test_external_header_benchmark.py tests/test_serving.py
```

Passed 29 tests.
