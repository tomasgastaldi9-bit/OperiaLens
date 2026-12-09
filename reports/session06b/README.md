# Session 6.1 · Advanced features, ranking and a conservative hybrid

Source commit: `782674fc8b34371ce0d299242d25ff9bb38f2cde`. The original model and reports, 500 V2 images, OCR and 18,073 candidates are frozen. All choices below used the 18 training families. The 100 validation images have been inspected in previous sessions and are used as a diagnostic. The six test families remain sealed.

## Error audit

The original model selected a value with tax evidence in 56 subtotal slots and 56 total slots. It also selected subtotal evidence for 15 tax slots. These counts attribute a source field using matching value and spatial overlap in evaluation only. Multi-source and unattributed cases remain distinct. A candidate-count coefficient of −2.16 standardizes differences across groups but candidate count is constant within a document and field. That coefficient cannot resolve relative order within an amount group. The historical model's validation AP was 82.99%; evidence-aware conditional Top-1 was 72.23%. Every reachable field had a positive representative among its top three. [Archived confusion audit and examples](historical_audit.json)

Top-k and MRR rank distinct normalized values, each represented by its highest-scored candidate. Evidence correctness uses the representative's label. Top-k over all non-null fields counts missing candidates as failures; conditional rates use fields with at least one positive candidate. MRR gives an unranked positive zero. The report separately gives value-only hits. The candidate ceiling is unchanged at 497 of 685 diagnostic fields (72.55%).

## Experimental design

We add 15 association features based on OCR label tokens and normalized text height. They cover geometry relative to the nearest field-specific label, vertical and horizontal overlap, row and column offsets, closest competitor, relative rank, gaps to other candidates and local density. Six context features cover observed monetary neighborhoods, repeated amounts and nearby currency markers. Four arithmetic features summarize the residual and support for combinations of distinct observed spans with up to four proposals per counterpart field. Equality uses Decimal. Missing combinations stay missing. A negative tax or refund can satisfy the equality and no monetary ordering is assumed. The frozen upstream candidate generator still limits which signed amounts reach the model. Field interactions use products of field indicators and eight geometric terms. Label tokens and candidate boxes are runtime observations. Reference boxes, family IDs and rule decisions are excluded from the new feature matrices.

Five folds reuse the prior family grouping and refit imputation, scaling and encoding inside each fit partition. The original ablated feature set is common across new variants. We compare a legacy refit at C=0.1 and five variants at C=0.1 and 1.0, with unweighted loss. For each run, choose cutoff and margin by maximum training OOF macro value F1, breaking ties by evidence F1. These selection scores are diagnostic OOF estimates, not nested-CV estimates. The fallback uses a separate constraint. Maximize extra evidence-correct predictions while requiring precision on additions to reach the training rules' evidence precision (92.30%). That selected interactions without arithmetic, C=1, cutoff 0.65 and margin 0.15. All existing rule outputs are retained. [Grouped training runs](training_grid.json)

| Feature set | Selected C | Training OOF macro F1 | Diagnostic macro F1 |
| --- | ---: | ---: | ---: |
| Original features | 0.1 | 56.77% | 56.75% |
| + Geometry | 1.0 | 80.01% | 80.20% |
| + Monetary context | 1.0 | 79.72% | 79.92% |
| + Arithmetic, no interactions | 1.0 | 79.76% | 80.03% |
| + Interactions, no arithmetic | 1.0 | 80.24% | 80.35% |
| + Interactions and arithmetic | 0.1 | 79.83% | 79.95% |

Geometry accounts for the dominant gain. Adding arithmetic to the interaction variant at C=1 lowered OOF macro F1 from 80.24% to 79.67%. Without interactions, it moved from 79.72% to 79.76%. This experiment gives no robust incremental gain for arithmetic. Repeated values can satisfy several plausible combinations and the bounded pools may omit the true combination. Interactions made a smaller gain than geometry, so carry the geometry-only model as a simple comparator.

## Diagnostic comparison

| Architecture | Field macro F1 | Evidence precision | Evidence recall | Coverage | Exact invoices |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original rules | 63.62% | 96.05% | 53.28% | 54.29% | 0 |
| Original logistic | 56.75% | 64.88% | 51.24% | 77.29% | 0 |
| Improved logistic with arithmetic | 80.03% | 95.24% | 70.07% | 72.00% | 34 |
| Interactions without arithmetic | 80.35% | 95.63% | 70.36% | 72.00% | 38 |
| Conservative hybrid | 80.40% | 95.45% | 70.51% | 72.29% | 38 |

The hybrid added 126 answers to rule abstentions, of which 118 were correct and eight were errors. The improved logistic without interactions added 118 correct and 15 erroneous answers to rule abstentions and removed nine answered slots. The interaction model without arithmetic added 120 correct and ten erroneous answers, removed six and chose a different representative in four answered slots. No rule answers were removed or changed by the hybrid. The logistic with interactions without arithmetic cut the historical tax-to-subtotal and tax-to-total errors from 56 each to zero each on these same pages. Its conditional Top-1 was 99.80%, conditional Top-3 was 100%, and conditional MRR was 99.90%. Plain Top-1 was 72.41%, with the candidate ceiling unchanged. The hybrid subtotal, tax and total F1 were 80.45%, 88.51% and 85.19%. Its JPEG/low-resolution F1 was 8.64%, versus 92.19% or higher for clean, shadows and perspective. [Per-field and degradation metrics, deltas and examples](diagnostic_validation.json)

At the rules' 380-answer coverage, geometry alone gave 98.68% evidence precision versus 96.05% from the rules. At diagnostic precision at least 96.05%, geometry alone reached 69.93% recall, versus 53.28% from the fixed rules. The original logistic reached 78.42% precision at equal coverage and 37.52% recall at the precision floor. The hybrid's retrospective curve reached 61.02% recall at the precision floor. Its frozen policy accepted more answers and consequently ran slightly below the floor on validation. Prefixes use descending scores with stable candidate-index ties and can split score ties. They describe retrospective matching rather than a newly tuned deployment policy. [Risk–coverage plot](risk_coverage.png)

## Reproduction and next session

```sh
uv sync --locked
uv run --locked python -m operia.ranking_audit
uv run --locked python -m operia.ranking_experiment
uv run --locked python -m operia.session06b_notebook
uv run --locked pytest -q
```

Full Git history supplies the frozen source artifacts. JSON and compressed JSON in this directory preserve fitted coefficients and transforms, row-aligned predictions, OOF scores and curves. Wall-clock fit times can vary. The [executed notebook](../../notebooks/06b_advanced_features_and_ranking.ipynb) includes independent exercises on ranking metrics, variable interactions, ablations and risk–coverage.

Close the logistic feature search here. The next session can compare nonlinear models against frozen rules, the geometry-only logistic and the rule-preserving hybrid. Use the same candidates and family-grouped training folds, compare ranking and final field decisions, and keep the reserved families for an independently specified test. The poor JPEG candidate ceiling remains a separate upstream bottleneck. Nonlinear model training is outside session 6.1.
