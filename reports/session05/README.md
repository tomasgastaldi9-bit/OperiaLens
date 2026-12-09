# Session 5 · Feature engineering

Source: session 4.1 commit `5f908f768113c05e5b6919c9588c9bb8345c5b8e`. This session prepares the 500-image V2 pilot for later logistic regression. The six test families are reserved. The frozen candidate exports and historical images remain unchanged.

## Block A · Bounded JPEG study

The paired experiment used nine fixed training originals (IDs 0–8). Each is evaluated for all eight combinations of Gaussian blur (σ = 0.9), half-resolution downsampling and JPEG quality 27. The order is blur, downsample, encode/decode, then resize back. The compound images are checked pixel for pixel against the existing hashed profile. A separate four-setting comparison uses the compound images. Local CLAHE is applied around pixel-detected small dark components, independently of reference text and boxes.

| Training condition | Micro CER | Micro WER |
| --- | ---: | ---: |
| Clean control | 1.07% | 5.05% |
| Blur alone | 2.70% | 14.65% |
| Downsampling alone | 3.20% | 18.18% |
| JPEG alone | 1.78% | 8.59% |
| Downsampling + JPEG | 15.64% | 50.00% |
| Compound, existing OCR | 27.86% | 72.22% |
| Compound, 2× OCR scale | 25.30% | 76.26% |
| Compound, local contrast | 44.85% | 87.88% |
| Compound, local contrast + 2× | 46.41% | 92.42% |

Averaged across the other factorial settings, downsampling added 32.83 percentage points of WER, versus 17.17 for blur and 18.43 for JPEG. The compound effects are larger than the effects seen in isolation. Upscaling reduced character error in the compound condition but increased word error. The contrast operation was localized around small components, while the error rates measure the full page. This small sample cannot establish the best treatment for every font or layout, or how much of the remaining loss is caused by OCR segmentation versus irreversible glyph loss. No variant was promoted into the feature corpus. The study records native and reconstructed reading order, page counts and edit denominators. [Raw study](jpeg_study.json)

## Block B · Feature matrix and supervision

| Partition | Images | Candidates | Positive | Negative | Indeterminate | Rejected by rules |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 400 | 14,448 | 2,037 | 12,205 | 206 | 10,748 |
| Validation | 100 | 3,625 | 514 | 3,068 | 43 | 2,655 |

The 113 columns come from 25 numerical features, 25 missingness indicators, and one-hot field, OCR anchor and lexical format. Page coordinates are divided by width or height. Anchor gaps are measured in median glyph heights. Text features describe length and character composition. Context features describe competing candidates and repeated values in the same field and page. OCR features include token confidence and the gap to the strongest same-field confidence. Features exclude reference values, reference IoU, truth, IDs, raw value strings, split, degradation tags and deterministic rule outcomes. The split guard checks family, original and image hash intersections. In-pilot field names are inference inputs describing the candidate task.

Fit numerical medians, means, population standard deviations and one-hot vocabularies on labeled training rows. Validation and indeterminate rows use the frozen transform. Keep distinct missing and unknown categorical indicators. Constant numerical columns get a unit scale. IQR fences describe outliers without dropping rows or clipping feature values. In training, 2,120 rows lacked an anchor gap and 2,105 mean-confidence values fell beyond the IQR fences. Label edits have IQR zero, so 260 one-edit cases are flagged despite being valid. Candidate count correlated with distinct value count at 0.996 and with the target at −0.412. Compare correlated columns in grouped training folds and use regularization. These figures are descriptive and rows within a document are dependent. [Distributions and imbalance](features.json) · [Training correlations](correlations.json)

Artifacts share row order within each split:

- `{split}_X.npz` contains the numerical feature matrix `X`.
- `{split}_y.npz` contains `y` and `supervised_mask`. Label `-1` means indeterminate. Exclude it from loss and candidate-level binary metrics, but keep it to test abstention at the document level.
- `{split}_evaluation.json.gz` contains aligned candidate metadata and all documents, including pages with zero candidates. Use it for grouping, candidate ranking and reference evaluation only.
- `transformer.json` contains fitted parameters and ordered column names. The prepared NPZ matrices are for the final training/validation boundary. Regenerate feature fits within training CV folds.

## Next session · Logistic regression and field selection

1. Inside the 18 training families, use five reproducible family-grouped folds. Refit medians, vocabulary and scaling on each fold's fit rows. Tune using out-of-fold scores from training only. Keep duplicate variants and all rows of an original in one fold. Use the provided `grouped_folds` and raw `load_tables()` inputs.
2. Compare L2-regularized logistic regression with `C ∈ {0.1, 1, 10}`, unweighted loss and inverse-frequency class weights computed within each fit fold. Use an intercept. Score probabilities with $p=1/(1+e^{-(b+w^Tx)})$. Class weighting can affect calibration. If probabilities are presented as calibrated, calibrate inside training and report calibration error.
3. For each image and field, rank distinct normalized values by each value's highest candidate probability. Predict the best value only if it meets a probability threshold and clears the runner-up by a minimum margin. Abstain for missing candidates or tied top values. Pick these settings using training out-of-fold document metrics, then freeze them for the validation evaluation. The helper `select_values` implements this policy.
4. Compare candidate average precision and document-level field precision, recall, F1, exact invoices, coverage and abstentions with the deterministic rule baseline. Use macro F1 across fields to select the protocol, and report the candidate recall ceiling, breakdowns by degradation, and performance by selected coverage. Indeterminate candidate rows are excluded from binary metrics. Report selections on fields with null reference separately. Document-level comparisons must include empty pages.
5. Refit the chosen transformer and model on all eligible training rows, then evaluate validation once. Keep test reserved. No model was fitted in this session.

## Reproduce and practice

```sh
uv sync --locked
uv run --locked python -m operia.jpeg_study
uv run --locked python -m operia.session05_notebook
uv run --locked pytest -q
```

Full Git history is required to read the source artifacts at `5f908f7`. The JPEG command rebuilds and hash-verifies V2 images when the data directory is absent. The feature notebook rebuilds the exports and includes five exercises and an answer-check cell using real pilot rows. [Executed notebook](../../notebooks/05_feature_engineering.ipynb)
