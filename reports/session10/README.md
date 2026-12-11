# Session 10 · Multimodal extraction and candidate recovery

The V2 corpus, Tesseract OCR, candidate set and earlier results are frozen at `4e20dbb01440376f3338b9c499c47ce6578c6d49`. Six test families remain reserved. The logistic hybrid remains the primary output reference. Reused validation is descriptive. The experiment changes candidate sources on a bounded cohort while retaining the original fields, references and evaluation rules.

## A · Audit of unreachable evidence

The historical full validation ceiling is **497/685**. In its JPEG slice, 14 of 137 scorable fields were reachable. Among the other 123, the recorded OCR region mismatched in 99, no token was aligned in 18, five had an exact-letter case normalization witness, and one had a split-span witness. The audit distinguishes candidate generation (reference-normalizable regional text with no same-value proposal) from association (same value exists but its proposal misses evidence), plus conservative recognition/region and segmentation categories. A region mismatch can also reflect box or segmentation error, so it is reported as an unresolved combined category.

Visual review of 12 preselected training JPEG crops found readable supplier and invoice ID examples despite the baseline misses. Several digits and thin strokes remained difficult. Crops were chosen from audit references after scoring and never entered the OCR or multimodal inputs. Examples of new grounded recoveries include invoice number P-1004, EUR on 005, and the subtotal visible on 082. [Baseline audit](baseline_misses.json) · [Frozen misses sheet](baseline_visual_audit.png) · [Recovery crops](recovered_visual_audit.png)

## B · PP-OCRv5 Mobile CPU evaluation

PaddleOCR 3.8.0 and PaddlePaddle 3.3.1 run in a separate locked CPU environment. The official detection and English recognition artifacts are Apache-2.0 tagged. Revisions, payload sizes and SHA-256 hashes are pinned; local assets stay in the ignored data directory. The two training smoke images took 5.0–5.7 s per page in the initial run. Enabling oneDNN failed in the Paddle PIR ArrayAttribute conversion, so the bounded experiment used its working non-oneDNN CPU path. [Detector manifest](det_checkpoint.json) · [English recognizer manifest](rec_checkpoint.json) · [Paddle smoke](paddle_smoke.json)

The paired cohort has **24 training and 24 reused validation pages**. Four originals per split contribute all five degradation profiles, with four additional JPEG pages per split from separate originals. The fixed 48-page roster stores original PNG hashes. It deliberately overrepresents JPEG; its cohort recall cannot be compared directly with the full 100-page historical ceiling. Paddle runs on original pixels with its native word boxes. Tesseract uses the archived preprocessing and deskew, so this compares end-to-end OCR configurations. Paddle punctuation fragments are recombined within detected lines. Standalone exact labels can supply an omitted delimiter for matching; field values are always normalized from recognized text. Paddle uses the existing deterministic extraction geometry and stays outside the trained Tesseract classifier.

| Paired diagnostic OCR | All profiles CER / WER | JPEG CER / WER |
| --- | ---: | ---: |
| Frozen Tesseract | 10.61% / 31.04% | 28.54% / 74.73% |
| PP-OCRv5 Mobile English | 11.08% / 19.33% | 5.83% / 29.67% |

The table uses micro row-order errors. Native and row-order micro/macro metrics are reported by profile. Paddle's all-profile word-bag lower bound is 10.97% versus row-order WER of 19.33%, so order remains a separate source of error. On validation, Tesseract generated 844 proposals (100 positive, 184 admitted by geometry), while Paddle generated 877 (154 positive, 252 admitted by geometry). This is a measurable proposal distribution shift. The experiment uses a training-selected deterministic gate instead of transferring the logistic model or comparing confidence scales. Within each engine confidence is used only to choose a representative of the same deterministic value. [Per-field shift and OCR metrics](comparison.json)

## C · Image-only SmolVLM

SmolVLM-256M-Instruct ran locally in PyTorch CPU with the official Apache-2.0 Safetensors and pinned tokenizer. The card identifies The Cauldron and Docmatix as training sources. The Docmatix repository declares MIT; The Cauldron metadata has no single declared license. The underlying component and source-image rights were not verified or used. The weights and upstream tokenizer are used as distributed artifacts without the training data. [SmolVLM model card](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/README.md) · [Docmatix](https://huggingface.co/datasets/HuggingFaceM4/Docmatix) · [The Cauldron](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron) · [Pinned artifact hashes](vlm_checkpoint.json)

The two training smoke pages each exhausted 160 generated tokens and produced no acceptable JSON. The one bounded follow-up added a literal schema, cut the generation cap to 112 tokens, repeated those training pages and ran two fixed diagnostic pages. Only one of four outputs was syntactically valid and zero matched the complete seven-field schema. The valid output was a four-field partial object for JPEG 084. A retrospective audit of raw canonical key/string fragments found ten normalizable mentions, nine consistent with their field and one misassociation (1915.98 under subtotal on 080). None of those ten was outside all reference values; this does not clear hallucination risk in malformed text, other keys or new pages. The strict extractor admitted zero values. No generated span supplied a verified box. No financial arithmetic completed absent fields. The compact run took 62.93 s median per page with 2,237.73 MiB peak RSS. This supports stopping this candidate after the bounded trial. [Training smoke](vlm_smoke.json) · [Raw generations](vlm_predictions.json)

## D–E · Comparable outputs and selective fallback

Deduplicate by field, normalized value and box overlap (IoU at least 0.35), preserving every engine's witness and original score. Same-value boxes at different locations remain distinct. Candidate recall credits a field when any witness matches both value and appropriate evidence. Union decisions abstain on conflicting values and prefer the existing Tesseract representative on agreement. The union's oracle candidate recall is different from its extraction result.

| Paired validation method | Reachable / scorable | Evidence macro F1 | Evidence micro F1 | Value micro F1 | Coverage | Exact invoices |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tesseract + frozen logistic hybrid | 95 / 168 | 67.07% | 69.17% | 69.17% | 58.33% | 4 |
| PaddleOCR + deterministic extraction | 148 / 168 | 76.00% | 81.38% | 82.76% | 72.62% | 0 |
| Union + conflict-abstaining extraction | 151 / 168 | 76.02% | 81.38% | 82.76% | 72.62% | 0 |
| Primary with training-selected fallback | 151 / 168 available | 67.07% | 69.17% | 69.17% | 58.33% | 4 |

The union produces **56 new reachable fields**, 35 from JPEG. On the eight JPEG validation pages candidate recall moves from **6/56 to 41/56**. The union extraction gains 45 correctly grounded decisions and loses 19 previously correct decisions versus the primary, with four newly wrong decisions (three on prior abstentions). It returns 118 grounded outputs and 120 value-correct outputs. Abstentions are 46, against 70 for the primary. Validation in this sample had zero null reference slots. Training contains absent/ambiguous fields and exposes null selections by candidate policies. The report keeps both value and evidence scores, exact invoices, new errors and coverage, with degradation and field slices.

The training gate requires at least five additions and precision at least the primary's training evidence precision (90.10%). Agreement delivered 2/2, exact label 25/29, and the unfiltered deterministic fallback 27/32. No policy qualified and the primary remained unchanged. These policy choices preceded interpretation of diagnostic outcomes. The image-only model is compared on its own two matched diagnostic pages with the OCR outputs on those same pages. Its answers all abstain at the parser and its evidence score is zero. It is excluded from the grounded union. [Comparison and fallback trials](comparison.json) · [Candidate witnesses](candidate_provenance.json.gz)

The frozen Tesseract replay exactly reproduced the 48 primary value sets. Its median end-to-end latency was 0.510 s and Paddle's OCR-plus-candidate median was 3.800 s, with peak process RSS of 249.38 and 664.13 MiB. These wall-clock experiments overlapped other local runs on the CPU, so treat the latencies as observed resource measurements rather than isolated throughput benchmarks. VLM timing includes reading the image, processing and decoding. The union adds a separate per-page merge and selection time included in the JSON. [Primary replay](tesseract_replay_latency.json)

## Recommendation and reproduction

Freeze **Tesseract + logistic hybrid for answers**, with **PaddleOCR in shadow mode supplying the deduplicated, provenance-bearing candidate union** for dataset expansion and independent evaluation. This preserves four exact invoices in the paired cohort and lets a later independent experiment measure the new evaluation ceiling. Keep the automatic fallback disabled until a training-only selection policy can convert the extra grounded proposals into decisions at the required precision. The image-only trial demonstrated the need for both schema compliance and localizable evidence before adding a VLM to that path.

Run with the full Git history and a CPU environment with access to the pinned public artifacts. Assets are downloaded and hash-checked locally.

```sh
uv sync --locked
uv sync --project runtimes/paddle --locked
uv run --locked python -c "from operia.jpeg_study import inputs; inputs()"
uv run --locked python -m operia.recovery_audit
uv run --locked python -m operia.recovery_experiment --preflight
runtimes/paddle/.venv/bin/python runtimes/paddle/ocr_runner.py reports/session10/paddle_smoke_cohort.json reports/session10/paddle_smoke.json
runtimes/paddle/.venv/bin/python runtimes/paddle/ocr_runner.py reports/session10/paddle_cohort.json reports/session10/paddle_predictions.json
uv run --locked python -m operia.multimodal_vlm --smoke
uv run --locked python -m operia.multimodal_vlm
uv run --locked python -m operia.recovery_latency
uv run --locked python -m operia.recovery_experiment
uv run --locked python -m operia.session10_notebook
uv run --locked pytest -q
```

The [executed notebook](../../notebooks/10_multimodal_document_extraction.ipynb) includes patch geometry, autoregressive generation, zero-shot inference, hallucination, grounding, exercises and interview questions.
