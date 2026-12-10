# Session 9 · Frozen LayoutLM document embeddings

Source commit: `fc36247ca1521723f20d346a51c28a4130ec74ac`. The 500 V2 images, OCR, 18,073 candidates and family splits are frozen. The logistic hybrid is the reference. XGBoost, the Random Forest hybrid and the BCE MLP are archived comparators. The six test families remain reserved. The previously used validation is descriptive.

## Checkpoint provenance and CPU smoke test

The official model card and Hub revision endpoint resolved `microsoft/layoutlm-base-uncased` to `30e3cdd39c11f09757b0fcf7598533d05052acef`. The card declares MIT for the model repository. No separate tokenizer license file is listed in that revision; the tokenizer files come from the same MIT-tagged repository and their downloaded bytes were checked and recorded. Microsoft's upstream UniLM repository also declares MIT for its source code. The model card names IIT-CDIP Test Collection 1.0 and specifies 11 million documents and two pretraining epochs for the base model. The card does not establish redistribution or other rights over the source documents. No IIT-CDIP data was obtained, and the collection's separate terms were not verified. [Pinned model card](https://huggingface.co/microsoft/layoutlm-base-uncased/blob/30e3cdd39c11f09757b0fcf7598533d05052acef/README.md) · [Microsoft source license](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/LICENSE)

The official release offers `model.safetensors`. Its Hub LFS manifest reports **450,536,528 bytes** and SHA-256 **`12dc61379140da492da29b38b533cf1fd79e20adff5065a20651b4f7499cd922`**. The downloaded file matched the upstream size and digest. The four-page training smoke test measured **96.58 ms/page median** and **124.99 ms p95** for real-coordinate tokenization, encoding and pooling, at **819.61 MiB** peak process RSS with two CPU threads. It loaded 112,627,968 encoder parameters and enabled gradients for zero. [Smoke test](smoke.json) · [Locked revision and file hashes](checkpoint.json) · [Access status](access_status.json)

The model card describes a 12-layer encoder, hidden width 768, 12 attention heads, and approximately 113 million parameters. The pipeline uses CPU Torch 2.15.0+cpu, Transformers 4.57.6 and Tokenizers 0.22.2. Reserve roughly 450 MB of disk for weights plus the runtime and local cache. Two float32 representation sets at 18,073 rows and 1,545 columns need about 223 MB before metadata. These are disk estimates, not measured working-set memory. The smoke command measures peak process RSS, load time and per-page tokenization, encoder and pooling latency before any pilot run.

## Representation and evaluation protocol

Word order is derived from the frozen OCR rows. The official uncased WordPiece tokenizer maps OCR words to subwords. Each subword inherits its deskew-frame OCR box rounded and clipped to 0–1000. Candidate membership uses the original generated span in the same deskew coordinate frame and checks its joined text. Recognized label anchors come from OCR text. When multiple anchors exist, choose the nearest in token order for both conditions. Pool the mean of the last-layer subwords of the candidate and the label separately. Concatenate their means, an inference-available field indicator, and span/label availability flags. Reference values or boxes never go to the encoder. The mapping records candidate, word and subword positions.

The official tokenizer audit aligned **18,059 of 18,073** candidate spans (14 unmatched) and **15,413** labels. No pilot pages were empty or truncated. Median tokenization plus alignment took **2.10 ms/page**, with **4.92 ms p95** in this run. These measurements exclude encoder execution. Reproduce the audit independently with `uv run --locked python -m operia.layoutlm_embeddings --audit-tokenizer`. [Tokenizer audit](tokenizer_audit.json)

The model uses CPU, eval mode, frozen parameters, and Torch inference mode. Neutral mode changes all boxes to zero. It keeps shared reading order and anchor assignment and still uses a model pretrained with layout. It is an input ablation, not an independent text encoder. Special tokens have zero boxes in both modes. Reserve the final position for SEP under the 512-token cap. A partially truncated or unmatched span produces a missing vector and flag. Empty pages receive only special tokens. They remain in document and field denominators.

The experiment compares frozen manual-geometry logistic regression, neutral embeddings, real-coordinate LayoutLM, layout plus manual features, and a rule-preserving embedding fallback. The learned heads are two L2 logistic settings per representation (C=0.03 or 0.3). Cache embeddings once; verify revision, file digests and row alignment before training. Fit scaling and manual preprocessing inside the same five training families folds as earlier sessions. Select models, cutoffs and margins from pooled out-of-fold scores only. Activate fallback only when training OOF precision of additions reaches the rule floor. Report AP, ROC-AUC, Top-1/3 and MRR, field macro and micro scores, coverage, abstentions, exact invoices, null-field outputs, degradation slices and risk–coverage curves. Diagnostic latency includes OCR tokenization and encoder execution. That timer starts from frozen OCR rather than recomputing OCR. Report the head size and number of trainable parameters separately from the frozen model.

## Frozen references

| Frozen comparator | Field macro F1 | Evidence-correct fields |
| --- | ---: | ---: |
| Manual geometry logistic | 80.20% | 481 |
| Logistic hybrid | 80.40% | 483 |
| XGBoost original features | 81.16% | 487 |
| Random Forest hybrid | 81.15% | 491 |
| BCE MLP standalone | 79.77% | 479 |

These are historical results on the same candidate corpus. The unchanged evidence ceiling is 497 of 685 non-null fields. A better scorer can change the ordering of existing candidates. LayoutLM v1 consumes OCR text and boxes, so text absent from OCR is outside that experiment's recovery scope. [Preserved comparison](frozen_comparators.json)

## Measured encoder and head results

Both ablations encoded the complete 500-page pilot. Layout tokenization, encoding and pooling took **92.03 ms/page median** and **124.01 ms p95**. Neutral coordinates took 91.77 ms median. Peak encoder-process RSS was **1345.23 MiB**, including the cache buffers, tokenizer and Python runtime. The weights and cache matrices stay local. [Embedding run and cache digests](embeddings.json)

| Representation | Selected C | Training OOF macro F1 | Score cutoff | Margin |
| --- | ---: | ---: | ---: | ---: |
| neutral | 0.3 | 44.71% | 0.10 | 0.00 |
| layout | 0.03 | 44.42% | 0.20 | 0.00 |
| combined | 0.03 | 80.42% | 0.50 | 0.00 |

| Diagnostic method | Field macro F1 | Evidence precision | Evidence recall | Evidence-correct fields | Exact invoices | Candidate AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Neutral coordinates | 43.08% | 47.72% | 38.25% | 262 | 0 | 66.20% |
| Real coordinates | 45.47% | 58.62% | 39.71% | 272 | 0 | 71.65% |
| Real coordinates + manual | 80.98% | 95.69% | 71.24% | 488 | 33 | 99.18% |
| Rule-preserving embedding hybrid | 80.79% | 96.03% | 70.66% | 484 | 36 | 98.95% |

The frozen hybrid used **combined** features. It added **119 correct answers** and **5 errors** to rule abstentions, and preserved every rule selection. Its candidate AP describes its standalone scoring head. Full diagnostic metrics include ROC-AUC, ranking, risk–coverage and per-field/profile slices. [Grouped training](training_grid.json) · [Diagnostic metrics](diagnostic_validation.json) · [Risk–coverage curves](risk_coverage.png)

| Head | OCR tokens to score median ms | OCR tokens to score p95 ms | Head median ms |
| --- | ---: | ---: | ---: |
| neutral:0.3 | 91.60 | 115.25 | 0.291 |
| layout:0.03 | 92.79 | 130.42 | 0.284 |
| combined:0.03 | 92.92 | 130.59 | 0.348 |
| combined:0.3 | 92.82 | 130.48 | 0.315 |

The timer starts at frozen OCR tokens, includes tokenization and encoder execution, and excludes the OCR engine itself. For the combined variant, the legacy feature matrices were prepared separately; the resource record reports that additional preparation time across fit and validation. Serialized head coefficients and transform parameters take 179,295 bytes compressed, apart from the 450,536,528-byte checkpoint. A standalone embedding head has 1,546 learned coefficients and intercept entries; a combined head has 1,689. Encoder weights remain frozen. [Heads, transforms and run statistics](classifiers.json.gz)

The standalone embedding heads lagged the manual comparator. Real coordinates improved diagnostic macro F1 over the neutral input, while their selected training OOF F1 was slightly lower. Treat the layout-only gain as inconclusive. The combined model modestly improved diagnostic macro F1 over the archived logistic hybrid while yielding fewer exact invoices. It used the full manual feature set, whereas the archived geometry logistic ablated five manual features. This difference limits attribution of the combined gain to the encoder alone. Eight of 30 fold fits reached the 1,000-iteration cap, all at C=0.3 for embedding-only heads. The selected neutral refit also hit the cap. Both combined refits and the selected real-coordinate refit converged.

## Reproduce

Run in a workspace with direct access to the public Model Hub and its weight CDN. Large weights and embedding matrices are written under ignored `data/` paths and never added to Git. The exact revision, immutable URLs, expected size and hashes are already committed. Use `pin --revision <full SHA>` only to audit or repin official metadata deliberately.

```sh
uv sync --locked
uv run --locked python -m operia.layoutlm_checkpoint download
uv run --locked python -m operia.layoutlm_embeddings --smoke --threads 2
uv run --locked python -m operia.layoutlm_embeddings --threads 2
uv run --locked python -m operia.layoutlm_experiment
uv run --locked python -m operia.session09_notebook
uv run --locked pytest -q
```

If the smoke test indicates an impractical CPU budget, publish the actual smoke measurements and report any reduced cohort separately; avoid comparing its aggregate metrics with the full-pilot table. The lesson reads the experiment artifacts and displays the comparison. [Executed notebook](../../notebooks/09_transformers_document_intelligence.ipynb)

## Recommendation

Keep the logistic hybrid as reference. Before fine-tuning, run a matched manual-only control with the identical feature set to isolate the combined encoder contribution and predeclare a family-held criterion. If the encoder adds consistent value, compare a limited adapter or upper-layer adaptation under the same training-only protocol. Treat direct document extraction as a separate track with value and source-evidence metrics and report its candidate-generation ceiling before comparing end-to-end results.
