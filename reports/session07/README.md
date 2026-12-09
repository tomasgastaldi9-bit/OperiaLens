# Session 7 · Tree-based candidate ranking

Source: `a02f77acc1c634705bca1358ab350afbe138db0e`. The OCR, V2 images and 18,073 candidates from 500 pages were reused byte for byte. Only labeled rows contribute to supervised fits. All 400 training and 100 validation pages stay in field denominators. Six test families remain sealed. Validation was previously used for diagnosis and is descriptive here.

## Controlled training

Compare Decision Tree, Random Forest, sklearn HistGradientBoosting and CPU XGBoost. For each, test two fixed complexity settings with both the full original session-five feature set and that set plus the 15 session-6.1 geometry features. The geometry run adds the same columns to every architecture. Arithmetic and field interactions are excluded from the tree grids to keep this comparison bounded. Archived reference models retain their original features and policies.

The 16 configurations each use the same five family-grouped folds as session 6.1. Within each fold, refit median imputation, scaling and vocabularies on labeled fit rows. Fit trees on CPU with one worker. Maximize pooled OOF macro field F1, then evidence F1, with weighted precision on the fallback handled separately. The strongest standalone OOF result was XGBoost with original features at 80.31% macro F1; the archived geometry logistic was 80.01% and the logistic with interactions was 80.24%. For the hybrid, maximize additional correct selections subject to addition precision at least the training rules' 92.30%. This selects the 64-tree Random Forest with original features, cutoff 0.50 and margin 0.15. It retained 407 correct out of 434 OOF additions. [Grid, configurations and fold timings](training_grid.json)

## Diagnostic results

| Architecture | Original features macro F1 | With added geometry macro F1 | Original AP | Geometry AP |
| --- | ---: | ---: | ---: | ---: |
| Decision Tree | 79.65% | 78.97% | 96.10% | 96.90% |
| Random Forest | 80.73% | 80.18% | 98.97% | 99.54% |
| HistGradientBoosting | 80.75% | 80.62% | 99.39% | 99.66% |
| XGBoost | 81.16% | 80.47% | 99.28% | 99.68% |

The original feature table already contains label distances and geometry. Additional geometry improved pooled AP for all four model families, but none had higher diagnostic macro F1 after adding it. Decision Tree gained macro F1 from the geometry block in training OOF (79.08% versus 77.18%). That contrast illustrates why a single reused split does not settle which architecture works best. Above, compare each model at its own frozen training-derived policy.

| Architecture | Macro F1 | Correct with evidence | Evidence precision | Coverage | Exact invoices |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original rules | 63.62% | 365 | 96.05% | 54.29% | 0 |
| Logistic with geometry | 80.20% | 481 | 95.44% | 72.00% | 36 |
| Logistic with interactions | 80.35% | 482 | 95.63% | 72.00% | 38 |
| Conservative logistic hybrid | 80.40% | 483 | 95.45% | 72.29% | 38 |
| XGBoost with original features | 81.16% | 487 | 96.25% | 72.29% | 37 |
| Conservative Random Forest hybrid | 81.15% | 491 | 95.16% | 73.71% | 41 |

There were 700 field slots and 685 non-null fields, of which 497 (72.55%) had a positive candidate. The nonlinear hybrid adds 126 correct answers and ten errors to the rules, preserving existing values and candidate boxes. Relative to the logistic hybrid this is eight more correct answers and two more errors in aggregate. The scores reflect evidence correctness; the JSON also records value correctness, null-field errors, abstentions, confusion matrices, candidate and field precision/recall/F1, AP, ROC-AUC, Top-1, Top-3 and MRR by field/profile where applicable. The hybrid candidate metrics describe its fallback scorer. Hybrid ranking describes the policy's selected evidence rather than a free list of candidates. For XGBoost original, conditional Top-1 was 99.80%, Top-3 100%, MRR 99.90% and ROC-AUC 99.91%. Near-saturated ranking on reachable groups leaves little room for a more flexible scorer. [Diagnostic metrics and slices](diagnostic_validation.json)

At the rules' 380-answer coverage, XGBoost original yielded 99.47% evidence precision. At precision at least the rules' 96.05%, it reached 70.22% recall; the Random Forest hybrid prefix reached 70.51%. These are retrospective ranked prefixes with stable tie ordering, distinct from the frozen cutoff and margin. [Risk–coverage plot](curves.png)

## Complexity and interpretation

| Model with original features | Trees | Max observed depth | Total leaves | Fit seconds | Batch P50 ms | Compressed model bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 1 | 9 | 37 | 0.056 | 0.239 | 3,111 |
| Random Forest | 64 | 10 | 4,527 | 0.514 | 7.271 | 238,866 |
| HistGradientBoosting | 60 | 6 | 420 | 0.367 | 2.986 | 27,447 |
| XGBoost | 90 | 4 | 712 | 0.398 | 3.066 | 28,245 |

The latency batch has 3,625 pretransformed candidates and excludes OCR and preprocessing. Archived logistic geometry and interactions scored the same batch in roughly 0.112 and 0.179 ms when replayed with their stored coefficients. Their coefficient JSON payloads were about 2.4 and 5.0 kB, excluding transforms. Timings fluctuate and serialization formats differ.

Decision Tree original had a mean fit-minus-held AP gap of 6.89 points. Random Forest original and XGBoost original had gaps of 1.23 and 0.73 points. Grouped AP is evidence about model stability on these families, neither a holdout on new data nor evidence of OCR robustness. Internal importance is impurity reduction for sklearn CART/forest and gain for XGBoost, with different scales and split-selection biases. Correlated features can divide or substitute for importance. Held-cohort group permutation preserved one-hot and missingness blocks and usually shuffled within field. The largest conditional Top-1 drops for XGBoost original were existing anchor features (35.05 points) and text shape (26.00). Shuffling generates synthetic feature combinations, so this measures model reliance in a specific perturbation, not causal effects.

Native TreeSHAP explains raw XGBoost logits and was checked for additivity. On `080_clean`, XGBoost geometry scored the correct subtotal 1774.06 at 0.997. The strongest contributions included gap to the best candidate (+1.694 logit) and own versus competing anchor (+1.128). On `080_rotation`, those cues also strongly favored 1774.08, scored 0.959. The correct amount was missing from the frozen candidates; the model confidently associated the OCR error with the right label. A third example explains an available invoice ID that the policy abstained on. [Permutation runs and TreeSHAP explanations](interpretation.json)

## Reference and PyTorch handoff

Keep the conservative logistic hybrid as the reference. It recovered 483 of 497 reachable fields at lower scoring cost, and the nonlinear hybrid's eight additional recoveries and two additional errors come from reused validation. Carry XGBoost original as a compact standalone challenger and Random Forest as the measured fallback challenger. Prefer logistic regression when transparent coefficients, inference cost and reproducibility dominate. Prefer a tree ensemble when grouped training evidence supports threshold interactions or nonlinear effects that a linear model misses.

The next experiment can reuse the frozen pilot with a CPU PyTorch MLP. Use the same grouped fold assignments and fit transforms inside each fold. Freeze a small width/depth grid, use logits with `BCEWithLogitsLoss` and mask label −1, and export row-aligned scores for the same distinct-value field policy. Compare a pointwise model with a small within-field pairwise objective only on groups with known positives and negatives. A batch for pairwise loss should preserve document/field groups; image, original and family IDs act only as grouping keys. Before interpreting diagnostic validation, require a clear OOF gain on conditional ranking and document decisions. Keep test untouched until an independent protocol is frozen. No neural model was trained here.

## Reproduce

```sh
uv sync --locked
uv run --locked python -m operia.tree_experiment
uv run --locked python -m operia.tree_interpretation
uv run --locked python -m operia.session07_notebook
uv run --locked pytest -q
```

The pinned CPU XGBoost package is Apache-2.0 and scikit-learn is BSD-3-Clause. Run against the full Git history. The committed joblib estimators can be replayed with the saved transforms using the locked versions. Load serialized estimators from the trusted experiment only. The [executed notebook](../../notebooks/07_tree_based_models.ipynb) includes a NumPy CART implementation, exercises with checks and interview prompts.
