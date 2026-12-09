# Session 6 · Logistic regression

The experiment starts from `46a64c6dcb3a8699c4471f464debb7e7e0edddfd` and uses the frozen V2 candidate corpus. There are 18,073 candidates across 500 images. Training fits use the 14,242 known labels from 400 pages. The 206 indeterminate training rows and 43 indeterminate validation rows receive scores and remain available for document abstention evaluation. They are excluded from binary loss and candidate metrics. The six test families remain reserved.

## Training protocol and selection

Five family-grouped folds held out 85, 90, 85, 75 and 65 training pages. Each original and all its variants stay in a single fold. Folds are constructed from the document manifest, including pages with no candidates. Every fit learns imputation, standardization and categorical vocabulary on its eligible fit rows. All 60 grid fits converged. The final L-BFGS fit used 123 iterations and about 0.096 seconds in this run. Fit time and iterations are recorded for each fold, alongside coefficient vectors and feature names. The pinned scikit-learn release emitted a deprecation warning for the requested `C` API.

The 12 configurations combine `C ∈ {0.1, 1, 10}`, balanced or unweighted loss, and all features or an ablation. The ablation drops five correlated numerical columns and their missing indicators: label below, right and left-offset distances, field distinct value count, and alphabetic fraction. The selection scores a fixed grid of seven score cutoffs and three margins on out-of-fold training predictions. The winning criterion is field macro value F1, with macro evidence F1 then AP as tie-breakers. The chosen setup was unweighted, `C=0.1`, ablation enabled, score cutoff 0.20 and margin 0.00. Exact ties between distinct values abstain. Its out-of-fold field macro F1 was 56.77% and AP 83.07%. With the same `C` and weighting, the full feature set gave 56.54% macro F1. The gain is small and the fold policy scores are selection diagnostics, not an independent performance estimate. [Grid and fold diagnostics](cross_validation.json)

## Validation on the frozen 100 pages

Known-label candidate confusion matrix at 0.50, with rows actual negative/positive and columns predicted negative/positive, was `[[3033,35],[232,282]]`. Candidate precision was 88.96%, recall 54.86% and F1 67.87%. Average precision was 82.99%, ROC-AUC 96.20%, log loss 0.1606 and Brier score 0.0515. Candidate AP measures discrimination across all candidate rows. The field policy instead chooses one value per field and uses the highest score among repeated values, so strong candidate AP can coexist with poor within-field ranking.

Ten equal-width reliability bins gave ECE 0.0177. This pooled summary can hide deviations in individual bins and by degradation. No calibrator was fitted. Outputs are logistic scores. The local CPU median prediction latency was 0.214 ms for the entire 3,625-row transformed validation batch, with p95 0.341 ms. Those timings omit OCR and feature extraction. Ranking plus evaluation took 8.44 ms in the recorded run. [Metrics, precision–recall points and reliability bins](validation.json)

| Validation metric | Rules | Logistic |
| --- | ---: | ---: |
| Field macro F1 | 63.62% | 56.75% |
| Field micro precision | 96.05% | 64.88% |
| Field micro recall | 53.28% | 51.24% |
| Field micro F1 | 68.54% | 57.26% |
| Value accuracy over all slots | 54.29% | 51.14% |
| Evidence accuracy over all slots | 54.29% | 51.14% |
| Coverage | 54.29% | 77.29% |
| Abstentions | 320 | 159 |
| Predictions on 15 null reference fields | 0 | 8 |
| Entire invoices correct | 0 of 100 | 0 of 100 |

Both methods use 700 field slots and the same frozen references. Candidate recall limits evidence recovery to 497 of 685 scorable fields (72.55%). The raw value ceiling equals the evidence ceiling on this split. Value correctness and spatial evidence correctness are measured independently and happen to agree for the selected values here. If rules uniquely select a normalized value, the representative is the surviving candidate with highest OCR confidence, using stable order to break equal confidence. Rules abstain on competing values. The logistic method selects the highest-scored candidate representing each value, then compares the two highest distinct values. Both tables retain blank-candidate documents in their denominators if they occur. There were none in this split, and the integration tests include one.

| Validation degradation | Rules micro F1 | Logistic micro F1 |
| --- | ---: | ---: |
| Clean | 80.35% | 67.17% |
| Shadows and noise | 80.87% | 66.17% |
| Rotation | 78.07% | 63.88% |
| Perspective | 78.95% | 64.34% |
| JPEG and low resolution | 1.33% | 8.05% |

## Interpretation and next experiment

The logistic score improved supplier and invoice number F1, but lost most of the baseline performance on subtotal and total. The total had 5.78% F1 versus 84.47% for the rules. For `080_clean`, the model selected 1915.98 for both subtotal and tax. Both values were available as correct candidates, and the selected amount was a repeated payment value elsewhere on the page. In the same page the currency was unreachable, an upstream candidate failure. The model recovered four positive candidates rejected by the rules, including the supplier on `084_jpeg_low_resolution`. The rules abstained in all four cases. Overall the model selected 176 rule-rejected candidates, 172 of them incorrect. [Row-aligned scores and selections](validation_predictions.json.gz)

The candidate-count coefficient was −2.16 per training standard deviation. Span length was +1.93, and the mixed-format indicator was +2.92. These are conditional log-odds coefficients. Candidate count is almost constant among competitors for a given field on the same page, so it can help pooled AP without distinguishing which amount belongs to that field. Correlated features and one-hot coding also make weight magnitude a poor causal indicator.

Grouped learning curves held the five family partitions fixed. Mean AP rose from 78.33% on four fit families to 82.65% on eight and 83.07% on 14–15. Field macro F1 rose from 54.70% to 56.48% and then 56.56%. The error bars are fold standard deviations and the full point mixes 14 and 15 families. The curve reuses the training folds employed for configuration selection. It serves as a learning diagnostic. [Curves](curves.png)

Improve features before scaling or moving to nonlinear models. Start with candidate-to-label assignment, relative ranks within each field, and amount-specific context that distinguishes subtotal, tax and total. Evaluate those changes on training families with the same frozen corpus. The weak gain beyond eight fit families and the systematic amount swaps motivate this priority. Keep the deterministic baseline for extraction while improving the model.

## Reproduce and practice

```sh
uv sync --locked
uv run --locked python -m operia.train_logistic
uv run --locked python -m operia.session06_notebook
uv run --locked pytest -q
```

Keep the full source history because the feature loader reads committed frozen artifacts. The model is a portable JSON coefficient vector plus intercept. `transformer.json` contains the transform and `model.json` includes the selected feature mask and policy. The integration test recomputes validation scores from these artifacts. Timings depend on the host. The [executed notebook](../../notebooks/06_logistic_regression.ipynb) contains a NumPy gradient-descent example, math exercises with an answer key, and interview questions.
