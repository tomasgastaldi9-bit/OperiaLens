# Session 8 · Deep learning on CPU

Source: `17b55a27fe35a05aa17a904ff946a026c641e773`. The 500 V2 images, OCR, 18,073 candidates and classical references remain frozen. PyTorch 2.15.0+cpu (BSD-3-Clause) is resolved from its CPU wheel index. Execution uses deterministic operations and one CPU thread. The six test families remain sealed. All reported validation scores are descriptive because the 100 pages were already used for diagnosis.

## Training protocol

The 143-dimensional input combines the session-five features and the 15 geometry features with their missing indicators. Candidate labels are 1 for correct value and evidence, 0 for known negative and −1 for indeterminate. Only known targets contribute to loss. All candidates receive scores and all pages remain in field denominators.

Use the same five outer family folds as sessions 6–7 (seed 6). A deterministic 20% subset of each outer fit's families, selected with seed 800 plus fold index, serves as an inner stopping split. Refit all data-dependent transforms on the inner fit rows. Monitor each objective's own loss on its inner held families, with at most 28 epochs, five epochs of patience, and minimum improvement of 0.0001. The chosen epoch is then replayed from a fresh initialization on the complete outer fit partition, with freshly fitted transforms. The external fold contributes only to OOF scoring. The final refit uses the median inner-selected epoch count for the selected configuration. Saved curves include inner fit, inner stopping, and outer refit losses. All runs produced finite losses; reaching the epoch cap is a training limit. [BCE logs](bce_training.json) · [Pairwise logs](pairwise_training.json)

The four shared configurations are 32, 64, and 64→32 hidden units at rate 0.001 and weight decay 0.0001, plus a 64→32 variant at rate 0.003, decay 0.001 and dropout 0.15. This fourth configuration bundles changes to bound the grid. It cannot attribute gains individually to dropout, learning rate or decay. ReLU hidden layers use He initialization, the scalar output uses Xavier, and AdamW uses 256 candidates per pointwise minibatch or 32 intact groups per ranking minibatch.

For a candidate with logit $z$ and label $y$, BCE minimizes $\operatorname{softplus}(z)-yz$. Pairwise training minimizes $\operatorname{softplus}(z_- - z_+)$ for all observed known positive-negative pairs in each document/field. It gives each eligible group equal weight. No pair crosses a document or field, and indeterminate rows and other positives never serve as negatives. Groups without both classes generate no ranking loss. The loss is invariant to additive shifts in logits. We subtract the mean logit on labeled fit rows and take a sigmoid when applying absolute policies to pairwise scores. This reduces arbitrary shift variation and does not calibrate score levels across documents.

## Training-selected choices and diagnostic results

| Objective | Best OOF field macro F1 | OOF candidate AP | OOF conditional Top-1 |
| --- | ---: | ---: | ---: |
| BCE | 79.87% | 99.05% | 99.65% |
| Pairwise | 76.98% | 67.56% | 99.55% |

Pick standalone models and their score/margin policies by pooled OOF macro value F1 then evidence F1. BCE selected the regularized 64→32 model with cutoff 0.50 and margin 0.15. Pairwise selected the baseline 64→32 model with cutoff 0.80 and zero margin (exact ties abstain). The fallback independently maximizes correct additions on training OOF, requiring their evidence precision to meet training rules' 92.30%. BCE selected width 64, cutoff 0.65 and margin 0.15, with 405 of 428 additions correct. None of the pairwise proposals met the floor, so the frozen pairwise hybrid returns the rule decisions unchanged. Each field uses the best candidate per normalized value before applying its policy.

| Diagnostic architecture | Macro F1 | Micro F1 | Evidence precision / recall | Correct evidence | Coverage | Exact invoices |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rules | 63.62% | 68.54% | 96.05% / 53.28% | 365 | 54.29% | 0 |
| Logistic hybrid | 80.40% | 81.11% | 95.45% / 70.51% | 483 | 72.29% | 38 |
| XGBoost original | 81.16% | 81.78% | 96.25% / 71.09% | 487 | 72.29% | 37 |
| Random Forest hybrid | 81.15% | 81.77% | 95.16% / 71.68% | 491 | 73.71% | 41 |
| BCE standalone | 79.77% | 80.44% | 94.66% / 69.93% | 479 | 72.29% | 36 |
| BCE hybrid | 80.35% | 81.04% | 95.82% / 70.22% | 481 | 71.71% | 38 |
| Pairwise standalone | 76.36% | 77.34% | 84.58% / 71.24% | 488 | 82.43% | 30 |
| Pairwise hybrid | 63.62% | 68.54% | 96.05% / 53.28% | 365 | 54.29% | 0 |

The unchanged ceiling is 497 out of 685 non-null fields (72.55%). Diagnostic conditional Top-1 / Top-3 / MRR were 99.80% / 100% / 99.90% for standalone BCE and 99.60% / 100% / 99.80% for pairwise. Candidate AP / ROC-AUC were 99.10% / 99.88% and 59.78% / 92.99%, respectively. Near-saturated within-field ranking coexisted with poor pairwise global precision and ten selections on the 15 null-reference fields. BCE standalone made one such selection; its hybrid made zero. BCE standalone, BCE hybrid and pairwise standalone abstained on 194, 198 and 123 of 700 slots. The BCE hybrid added 116 correct and six erroneous selections to rule abstentions without changing rule answers. Relative to the logistic hybrid it returned two fewer correct and two fewer erroneous slots in aggregate. The difficult JPEG/low-resolution profile remains weak, with standalone F1 of 4.97% for BCE and 11.06% for pairwise. [Per-field, per-degradation and risk metrics](diagnostic_validation.json)

At the rules' 380-answer coverage, BCE standalone achieved 99.21% evidence precision and pairwise achieved 92.37% in the retrospective curves. At precision at least 96.05%, BCE standalone recovered 69.34% and pairwise standalone recovered 7.15%. These prefix curves are descriptive and can split ties; they do not replace the frozen cutoff and margin. [Training and risk–coverage plots](curves.png)

| Saved neural fit | Parameters | State dict bytes | Fit seconds | Median score batch ms |
| --- | ---: | ---: | ---: | ---: |
| BCE standalone | 11,329 | 48,125 | 0.761 | 1.213 |
| BCE fallback | 9,281 | 39,433 | 1.093 | 1.000 |
| Pairwise standalone | 11,329 | 48,505 | 0.916 | 1.135 |

Inference figures score 3,625 transformed candidates and exclude OCR, feature generation and policy evaluation. Model bytes are serialized state dictionaries and exclude transforms. Exact timings depend on the host.

## Recommendation and next experiment

Keep the logistic hybrid as the reference, with XGBoost and the Random Forest hybrid as challengers. The bounded MLP study gives no reason to extend optimization on these engineered candidate features. BCE is the stronger neural comparator for selective extraction. Pure pairwise loss learned near-saturated within-field order but did not learn reliable absolute abstention on unreachable fields.

For the next session, predeclare one CPU-friendly pretrained document encoder and verify its model-weight, tokenizer and data terms before use. First freeze its encoder and use OCR tokens and spatial boxes to score the same candidates, with the same grouped splits and frozen policy protocol. Compare text-only representations with layout-aware representations so any improvement can be attributed. Use the logistic hybrid and this BCE scorer as frozen comparators. If a later model proposes new candidates or reads images directly, evaluate that separately and report the new candidate ceiling alongside end-to-end results. Keep the reserved test families unopened until the independent protocol is frozen. No pretrained model was run in session 8.

## Reproduce and practice

```sh
uv sync --locked
uv run --locked python -m operia.neural_training bce
uv run --locked python -m operia.neural_training pairwise
uv run --locked python -m operia.neural_evaluation
uv run --locked python -m operia.session08_notebook
uv run --locked pytest -q
```

Use full Git history for the frozen inputs. The [executed notebook](../../notebooks/08_deep_learning_pytorch.ipynb) includes a NumPy forward pass and backpropagation, a central-difference check and a PyTorch Autograd comparison, plus exercises and interview questions. [Weights and model schema](models.json) · [Validation predictions](diagnostic_predictions.json.gz)
