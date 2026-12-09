# Session 4.1 experimental audit

Historical reference: `354eaa0d32aa89e5e0ed0bb775594ba20841aa6a`. The committed historical reports and notebooks are preserved byte for byte. The replay verifies each of the 36 baseline PNGs and 500 pilot PNGs against the historical manifests. Version two uses the same invoice IDs, reference values, splits and five profile names. Its manifest identifies the new PNG bytes and transformed spatial evidence independently of OCR. Six test families remain reserved. Candidate exports cover all 500 pages per version, including the difficult pages.

## Protocol

The bounded grid used nine predetermined training originals (IDs 0–8, five variants each). It compared PSM 3, 6 and 11, 150 and 300 DPI, 1× and 2× scaling, Otsu and local illumination normalization, and deskew. The fixed selection criterion was lowest row-order micro WER. The selected configuration was PSM 6, 300 DPI, 1×, illumination normalization and deskew. Its training WER was 9.80%, versus 29.60% for PSM 3 with original pixels. Validation was used for final comparisons and the deskew ablation only. The two-panel generator overlap caught during inspection of training examples was corrected before the final V2 evaluation.

The historical OCR text is the native Tesseract sequence. Row-order scoring reorders the same tokens using spatial rows normalized by glyph height. Word-multiset error is an order-independent lower bound, since repeated words and tokenization can mask semantic errors. CER and WER use Levenshtein after whitespace collapse. Micro rates divide summed errors by summed reference lengths. Macro rates average page rates. Raw edit counts and denominators are exported for every page. Perspective can still break row grouping, and a single linear order can penalize reasonable alternatives in multi-column pages.

## Verified causes

- **Clean images.** Historic native CER was 45.39% macro and 45.35% micro. Reordering the identical tokens lowered it to 0.22% macro and micro. Historic native WER was 50.79% and its bag-of-words lower bound was 0.79%. Recognition was already strong. The selected setting yields 0.33% clean micro CER and 1.59% clean micro WER.
- **Shadows.** The historic blur was visibly smooth and the shadow remained human-readable. The original shadow model subtracts a vertical dark band from every pixel, then clips it. Its example shadow reduced the flat top patch to 150.6 gray levels with 8.1 SD, and clipped 0.76% of all pixels to black. V2 uses multiplicative directional illumination and lower sensor noise. The corresponding sample had zero black clipping and a 5.0 SD in that patch. With layout and shadows frozen, the training shadow WER dropped from 90.40% to 2.53% by switching from original pixels to illumination normalization under PSM 6. The revised shadow model alone gave 2.02% WER versus 2.53% in the nine-page paired control under the selected OCR. The main measured recovery came from preprocessing.
- **Rotation.** A fixed 12-pixel row tolerance split labels and values at large horizontal separations on tilted pages. Under the revised pipeline, validation rotation recall after rules was 32.85% without deskew and 94.89% with deskew. Native OCR micro WER was 7.10% without deskew, but reordered WER was 43.02%, pointing to geometric grouping. Deskew estimates global rotation from image projections, normalizes row grouping by glyph height, and maps evidence back to original-image coordinates.

## Results

| Cohort | Historical V1 before / after rules | Revised pipeline on frozen V1 | Revised pipeline on V2 |
| --- | ---: | ---: | ---: |
| Overall | 70.91% / 56.63% | 88.48% / 83.81% | 72.76% / 70.97% |
| Validation | 69.64% / 50.66% | 87.01% / 79.56% | 72.55% / 70.80% |
| Validation shadows | 0.00% / 0.00% | 97.81% / 97.81% | 89.05% / 89.05% |
| Validation rotation | 81.75% / 6.57% | 94.89% / 94.89% | 87.59% / 85.40% |
| Validation JPEG and low resolution | 72.99% / 53.28% | 52.55% / 15.33% | 10.22% / 3.65% |

These are field-level candidate recall rates. Post-rule rates describe each version's own rules. The frozen comparison holds the images constant. V2 changes the layouts and shadow simulation, so its scores describe robustness to a different input distribution. Across V2, row-order CER was 6.57% micro and 6.59% macro. WER was 18.95% micro and 19.17% macro. The corresponding frozen V1 rates were 1.81% and 1.81% CER, and 8.79% and 8.85% WER. V2 validation JPEG/low-resolution micro WER was 74.94%. Smaller print and the blur/downsampling/JPEG combination are plausible contributors, but this experiment does not isolate their individual effects.

The V2 label audit verified 18,073 candidates, including 62 positives rejected by rules and 70 fields with multiple positives. In V2, 929 scorable fields fell into OCR recognition or segmentation, 61 into filtering, and 520 retained a true positive alongside a competing value. A future ranker can address the last category. Recognition misses require upstream work.

Start feature engineering and label review on the existing pilot. Defer scaling and supervised training until a training-only ablation separates blur, downsampling and compression, and checks how localized preprocessing affects small print. Preserve the hard profiles and both frozen manifests for the next comparison.

## Supervision and features

The candidate export includes normalized value, raw text, OCR confidence, span length, digit count, relative page box, row rank, closest known label, edit distance, competing label count and signed horizontal and vertical distances. Box geometry is available both in the deskewed frame and the input image frame. Deterministic rules annotate rejections while retaining the candidates. There can be multiple positives for a field. Ground-truth matching requires field, normalized value, and input-frame IoU of at least 0.35. Candidates for absent or ambiguous fields carry a null supervised label, allowing exclusion from training. Keep ground-truth fields, IoU-derived labels, invoice and family IDs, and rule outcomes out of the input feature table unless a later experiment explicitly calls for a measured rule feature.

Field-level diagnostics use rendered tokens as an oracle and audit observed OCR text in the reference region. Diagnostics distinguish recognized-but-missing proposals, normalization issues, spatial alignment, deterministic filtering and competing selection. Combined categories identify cases the oracle cannot separate confidently. The geometric matching threshold remains an approximation, especially across perspective and repeated values. The evidence overlay uses red for reference boxes, green for retained positives and ochre for rule-rejected positives.

## Reproduce

The OCR grid and dataset code were backed up incrementally in `92a654e` and `9e0847a`. Run from the repository root with the runtime and dependencies in the main README. A full Git history containing the historical commit is required. If image folders are absent, the replay regenerates them and checks the hashes before scoring. Existing images with mismatched hashes cause the run to fail.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python -m operia.session41
uv run --locked python -m operia.audit_labels
```

To reproduce the bounded grid too, add `--retune` to the session command.

## Active learning

Before opening the overlay, predict whether one low-recall perspective page failed at OCR, alignment, or candidate creation. Then inspect its raw tokens, the rendered oracle, and the rule flags. For a rotated page with several valid candidates, compare the label relation features before deciding which is best. Record the prediction and the evidence that changed your mind.
