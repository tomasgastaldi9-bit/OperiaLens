# Session 9.1 · Fine-tuning and PEFT

Source commit: `3a5dccaf51f0701769ff64beb751a582e20f9f7d`. The V2 images, OCR, 18,073 candidate rows, splits and historical outputs are frozen. The logistic hybrid remains the production-style reference. Prior inspection limits validation to descriptive diagnostics. The six test families remain reserved.

## Matched manual control

The historic geometry-only logistic model omitted five manual features and used a different grid. This control calls the same fold-local manual transformer as the combined LayoutLM run. Both start with the identical 143 manual columns, and only the combined model adds the pretrained embedding columns. Both use unweighted L2 logistic regression, C in {0.03, 0.3}, the identical five grouped folds, and the same out-of-fold (OOF) scoring and policy grids. Each picks its policy from pooled training OOF predictions, then uses that policy when reporting individual held-family results. These are development selection scores rather than independent estimates.

| C | Manual OOF macro F1 | Combined OOF macro F1 | Manual OOF AP | Combined OOF AP |
| --- | ---: | ---: | ---: | ---: |
| 0.03 | 79.66% | 80.42% | 97.10% | 98.97% |
| 0.30 | 79.94% | 80.11% | 98.56% | 98.65% |

Selected settings gain 0.48 percentage points of OOF macro F1 for the combined model. At matched C the differences are 0.76 and 0.17 points. The selected combined run improved individual family macro F1 in 12 of 18 families. Diagnostic macro F1 was 80.13% for the manual control and 80.98% for the combined model. These small improvements support a bounded adaptation experiment, rather than an extended search or a deployment change. [Matched control and all family results](manual_control.json)

## CPU adaptation protocol

The pinned Microsoft checkpoint is `30e3cdd39c11f09757b0fcf7598533d05052acef`, verified through the existing SHA-256 manifest. LayoutLM is MIT-tagged, the tokenizer is from the same repository, PyTorch is BSD-3-Clause, and Safetensors is Apache-2.0. The local LoRA implementation needs no extra package. The separate terms of the IIT-CDIP pretraining corpus remain **unverified**. The model card’s MIT declaration covers the model repository. The underlying documents have separate terms and were outside the experiment. [Checkpoint and provenance](../session09/README.md#checkpoint-provenance-and-cpu-smoke-test)

All methods use OCR tokens and quantized boxes through the actual encoder, and the same 1,545-input classifier over candidate and label pooling, field and availability. PyTorch executes real backward passes for the last encoder layer or for rank-4 LoRA on Query and Value in that same layer. The rest of the encoder stays frozen. Dropout applies only to LoRA’s input branch. No cached embeddings stand in for model operations. Weights that remain frozen receive no gradient. All valid candidates from an OCR page are processed together; labels marked indeterminate remain outside BCE loss. The fixed learning rates are 0.001 for the head, 0.00002 for the full last layer and 0.0002 for LoRA. AdamW uses weight decay 0.01. LoRA uses alpha 8 (scale 2) and dropout 0.05.

To bound CPU cost, each mode fits one epoch over two distinct originals per fit family, one deterministic variant per original, at most 30 images per outer fold and 36 in the final fit. The subsets and seed schedule are matched between modes. The full 400 training pages contribute to pooled OOF evaluation, each page only in its held family fold. Cutoffs and margins use only training OOF predictions. All 100 diagnostic validation pages retain their original slots, including the unchanged 497/685 evidence ceiling. Optimizer configurations were fixed before validation. The adaptation results compare limited-budget methods with one another. Their absolute scores against full-fit historical references are descriptive across different training budgets.

## Smoke tests

Three fit steps on training pages with two CPU threads measured median step times of 95.29 ms (frozen), 136.82 ms (last layer), and 150.22 ms (LoRA). Corresponding peak process RSS was 936.50, 1,002.93 and 937.25 MiB. The smoke timing includes gradient checks. Last-layer gradients were nonzero while the frozen base had none. LoRA's B gradient was nonzero at step one, A was zero initially and nonzero on later steps. [Frozen smoke](frozen_smoke.json) · [Last-layer smoke](last_layer_smoke.json) · [LoRA smoke](lora_smoke.json)

## Adaptation results

| Mode | Training OOF macro F1 | Diagnostic macro F1 | Evidence micro F1 | Evidence precision / recall | Conditional Top-1 | Candidate AP | Exact invoices | Coverage | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen encoder + classifier | 37.06% | 33.04% | 31.55% | 33.55% / 29.78% | 41.05% | 29.64% | 0 | 86.86% | 92 |
| Partial final layer | 38.33% | 34.44% | 33.18% | 35.37% / 31.24% | 43.06% | 32.84% | 0 | 86.43% | 95 |
| LoRA Query/Value | 37.06% | 33.04% | 31.55% | 33.55% / 29.78% | 41.05% | 29.76% | 0 | 86.86% | 92 |

| Mode | Trainable / total parameters | Peak RSS MiB | Fit seconds OOF sum / final | Inference ms p50 / p95 | Additional SafeTensors bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen encoder + classifier | 1,546 / 112,629,514 | 969.00 | 14.32 / 3.31 | 95.28 / 134.28 | 6,464 |
| Partial final layer | 7,089,418 / 112,629,514 | 1053.19 | 17.39 / 4.32 | 93.06 / 121.72 | 28,359,856 |
| LoRA Query/Value | 13,834 / 112,641,802 | 970.15 | 16.52 / 5.06 | 98.57 / 145.05 | 56,072 |

Inference includes recorded OCR tokenization and alignment, model forward and pooling. It starts from frozen OCR outputs. Fit time excludes held-page scoring. Peak RSS covers the full model, data preparation, training and scoring, with the separate artifact replay excluded. [Frozen run](frozen.json) · [Partial run](last_layer.json) · [LoRA run](lora.json) · [Paired-family and memory charts](comparison.png)

## Recommendation

Keep the logistic hybrid and close this adaptation stage. At the matched small budget, the last layer gained 1.26 points of training OOF macro F1 and correctly associated ten additional diagnostic fields versus freezing. LoRA gave effectively identical ranking and diagnostic decisions to the frozen control. The two settings train different parameter counts at fixed learning rates, so these results characterize the specific budget and scope. They do not estimate the outcome of more training, broader LoRA placement or full encoder fine-tuning. Both the matched manual control and the historical logistic hybrid remain far ahead on this cohort. Prioritize an independently specified direct-document extraction experiment if the next goal is to recover values absent from OCR.

## Reproduce and study

```sh
uv sync --locked
uv run --locked python -m operia.layoutlm_checkpoint download
uv run --locked python -m operia.peft_control
for mode in frozen last_layer lora; do
  uv run --locked python -m operia.peft_experiment "$mode" --smoke
  uv run --locked python -m operia.peft_experiment "$mode"
done
uv run --locked python -m operia.session09b_notebook
uv run --locked pytest -q
```

The external checkpoint stays under ignored `data/`. Published SafeTensors contain only the head, the head plus trained last-layer deltas against the pinned base, or the head plus LoRA matrices. The experiment reconstructs the saved extension and checks a validation page's scores. Software tests also cover the low-rank algebra, page sampling, masks and artifact shapes. [Executed notebook with exercises and interview questions](../../notebooks/09b_fine_tuning_and_peft.ipynb)
