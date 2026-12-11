# Session 11 · V3 dataset and independent synthetic evaluation

Starting point: `1d39eac9f67cf2e7d6685b9a51d2b2358ca0cff1`. The experiment generated **1,000 originals and 5,000 images** across 30 synthetic families. The original V2 pilot, Tesseract preprocessing, engine models and historical evaluations remain intact. LayoutLM, MLP and SmolVLM stay archived. [Preregistered protocol](PROTOCOL.md)

## Dataset and leakage audit

| Split | Families | Originals | Generated images | Tesseract cohort | Paired Paddle cohort |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 18 | 600 | 3,000 | 360 | 18 |
| Validation | 6 | 200 | 1,000 | 90 | 12 |
| Independent test | 6 | 200 | 1,000 | 120 | 24 |

The CPU budget bounded the OCR experiment to the preregistered family-stratified cohorts. The full datasets were generated. Tesseract uses all five profiles on each selected original. Paired Paddle covers clean and JPEG test images, with two originals per family. Paddle's training cohort contains JPEG only. Reported inference results apply to these cohorts. All manifests include the canonical values, transcription, transformed boxes, homography, quality metadata and byte-level PNG hashes. The original images can be regenerated from the pinned generator and runtime and stay outside Git.

The 30 families are distinct signatures built from six shared layout primitives (stacked, right-aligned, two panels, footer summary, cards and ledger). They vary placement, order, label set and typeface. The shared primitives bound the novelty of the synthetic test. Training, validation and test have 48, 48 and 47 distinct suppliers and 528, 195 and 191 distinct dates. Subtotals are distinct for each original within its split. The generator retains two currency conventions, grouped versus plain decimal strings, ISO and spelled-out dates, two label sets, and punctuation variation. Training has 54 absent taxes, 46 ambiguous totals and 110 repeated totals. Test has 18, 16 and 37 respectively.

Family IDs, original IDs, PNG SHA-256 hashes and normalized supplier strings have no cross-split intersections. The tests also compare V3 hashes against the frozen V2 pilot and compare projected evidence against the stored homographies. A 256-bit difference hash flagged 184 of 120,000 clean development pairs at Hamming distance at most 12. The nearest examples shared little content (none or only currency). No test pair was flagged at that threshold against training or validation. A perceptual threshold is a heuristic rather than a proof of semantic deduplication. Visual inspection of the overlay shows weaker JPEG strokes and the intended rotation and perspective on the evidence boxes. [Audit](dataset_audit.json) · [Near pairs](near_pairs_all.json) · [Visual evidence](all_visual.png)

## Freeze and development

The protocol was verified on GitHub before generation. The final development seal `28e90285d0c6f217c3f94dab332076cf4984639d` was verified on `origin/main` before test generation. It binds the models, transforms, policies, code, protocol, dependency locks, development manifests and OCR checkpoints. The generator, OCR runner and evaluation check the seal against the remote commit. [Seal](seal.json) · [Opening record](test_open.json)

Refit the logistic, XGBoost and Random Forest heads on training under the specified five family folds. Select extraction policies from training OOF scores. The historical hybrid runs with its original model and transforms. The conservative Paddle fallback remained **off**. Training exact-anchor additions were 31/42 correct, deterministic additions were 35/48, and agreement yielded one correct addition across one family. None met 95% precision with 12 additions and four families. Paddle's candidate provenance is preserved for evaluation without authority to change primary answers. [Fitted artifacts](frozen_models) · [Development results](evaluation_validation.json)

On the development learning curves, six families with two then four originals per family gave **72.97% → 77.31% macro evidence F1**. At 24 originals, six × four gave **77.31%** and twelve × two gave **76.99%**. At 18 families, two then four per family gave **77.67% → 77.83%**. The single nested sample shows an early benefit from more examples per family. The matched-size diversity comparison remained close, with limited evidence to identify the independent effect of diversity. [Curve data](learning_curves.json) · [Learning plot](learning_curves.png)

## Independent results

| Method on 120 test pages | Macro evidence F1 | Micro evidence F1 | Evidence precision / recall | Value accuracy | Exact invoices | Coverage | Abstentions | Null-slot errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historic logistic hybrid | 74.13% | 74.26% | 87.71% / 64.39% | 64.64% | 22 | 71.67% | 238 | 5 |
| Retrained logistic hybrid | 76.51% | 76.58% | 90.10% / 66.59% | 66.31% | 31 | 72.14% | 234 | 9 |
| XGBoost | 74.71% | 74.93% | 91.55% / 63.41% | 64.17% | 20 | 67.62% | 272 | 2 |
| Random Forest hybrid | 74.35% | 74.56% | 89.00% / 64.15% | 64.64% | 24 | 70.36% | 249 | 4 |

The full Tesseract OCR cohort reaches 568 of 820 non-null fields (69.27%). It has 840 field slots, including 20 absent or ambiguous fields. Row-order CER/WER were 7.82% / 20.82% micro and 7.83% / 20.84% macro. The retrained model's evidence F1 ranged from 58.52% on family 26 to 84.39% on family 25. The JPEG profile's 3.41% F1 and 15/164 candidate ceiling contrast with 92.36% F1 on clean pages. Value and evidence accuracy are recorded separately in the JSON. Its field, family, degradation and quality slices show where errors remain concentrated. [Independent metrics](evaluation_test.json)

| OCR or extraction on 24 paired test pages | Candidate recall | Evidence micro F1 |
| --- | ---: | ---: |
| Retrained primary | 80/164 (48.78%) | 59.92% |
| PaddleOCR deterministic | 118/164 (71.95%) | 64.54% |
| Union, abstain on conflict | 121/164 (73.78%) | 64.29% |
| Primary with frozen fallback setting | 121/164 available | 59.92% |

The union recovers **41 additional grounded fields**, 34 from JPEG. JPEG ceiling rises from 7/82 to 41/82. On the paired pages Tesseract CER/WER are 17.61% / 42.54% and PaddleOCR is 4.47% / 21.69% (micro, row order). The union's experimental decision policy adds 23 correct decisions and loses 16 previously correct decisions, with five newly incorrect outputs. The frozen fallback adds or changes zero answers. Neither Paddle-only nor the union policy matches the paired primary's six exact invoices.

The paired 95% percentile sensitivity interval for retrained minus historic **micro evidence F1** is **+0.49 to +4.19 points** by family, and **+0.26 to +4.33 points** by original (point estimate +2.32). For the union's candidate-recall gain on the paired subset, it is **+17.28 to +31.93 points** by family and **+19.51 to +29.88 points** by original (point estimate +25.00). The clustered bootstrap used 1,000 draws with pairing. There are only six family clusters. Original-level intervals have 24 or 12 clusters depending on the estimand, and ignore between-family uncertainty. This is independent evidence on generated documents from a shared generator.

On this CPU, median Tesseract OCR plus candidate generation was **209 ms/page** and mean amortized end-to-end for the retrained model was **213 ms/page**, including feature transformation, score and decisions. Paddle median OCR and candidates was **2,456 ms/page**. Peak observed worker RSS was **161 MiB** for the Tesseract parent (161 MiB for its largest child, measured separately) and **595 MiB** for Paddle. Concurrent OCR workers share the CPU quota. The individual RSS maxima are not a combined peak.

## Recommendation for real invoices

Advance **Tesseract + retrained logistic hybrid** as the lead candidate for the real-invoice evaluation, with the historical hybrid as the fixed comparator and Paddle in shadow mode. The retrained hybrid delivered nine more exact invoices in the independent synthetic cohort. It also produced nine answers on 20 null slots versus five historically, so the real-invoice protocol should predefine a null-error guardrail and report legibility and field-format shifts before deployment. Keep XGBoost as a precision comparator and leave automatic Paddle fallback off. Use a newly specified, privacy-reviewed real-invoice reference set. The sealed models and test decisions remain frozen.

## Reproduce

Use full Git history, DejaVu Core fonts, Tesseract 5.5.0 with the pinned English runtime data, and the locked CPU environments. [Font license](../font-license.txt) · [OCR and font hashes](../runtime-sha256.txt)

```sh
uv sync --locked
uv sync --project runtimes/paddle --locked
uv run --locked python -m operia.scale_dataset train
uv run --locked python -m operia.scale_dataset validation
for engine in tesseract paddle; do
  for split in train validation; do
    uv run --locked python -m operia.scale_ocr "$engine" "$split"
  done
done
```

Each OCR shard is atomic, hash-checked and cached in Git. To reopen the already-published test independently, use the SHA in `test_open.json` with:

```sh
SEAL=28e90285d0c6f217c3f94dab332076cf4984639d
uv run --locked python -m operia.scale_dataset test --seal "$SEAL"
uv run --locked python -m operia.scale_ocr tesseract test --seal "$SEAL"
uv run --locked python -m operia.scale_ocr paddle test --seal "$SEAL"
uv run --locked python -m operia.scale_evaluation test --seal "$SEAL"
uv run --locked python -m operia.session11_notebook
uv run --locked pytest -q
```

Caches with matching IDs and PNG hashes skip OCR. To refit development models, run `python -m operia.scale_models` and `python -m operia.scale_evaluation development` in a separate checkout at the pre-seal revision. Wall-clock fields and serialized artifacts may change even with deterministic scores. Reproducing the sealed test uses the exact published model files. The [executed notebook](../../notebooks/11_dataset_scaling_and_generalization.ipynb) includes questions on generalization, grouped bootstrap, leakage and distribution shifts.
