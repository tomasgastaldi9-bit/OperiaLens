# Operia Lens · Engineering case study

## Problem

Invoice extraction is useful only if the person reviewing it can distinguish model guesses, omitted fields and verified values. The application therefore exposes a traceable evidence box for an original answer and makes the final review an explicit step. Its demonstration covers seven invoice fields, on a CPU, with single-page English invoices in USD or EUR as the evaluated model scope.

## Experiment sequence

1. **Rules and geometry.** OCR token order made text-only extraction fragile in multi-column layouts. Spatial candidates and explicit normalization let the rules use both text and proximity. On the reconstructed baseline, OCR extraction F1 increased from 36.36% with text-only rules to 79.14% with geometry. Perfect reference-input scores helped identify OCR as one source of failure. [Baseline](../extraction.json)
2. **Supervised candidate selection.** The project separated candidate evidence recall from ranking quality and grouped development folds by family. The logistic head uses inspectable candidates and a margin between distinct values. The hybrid preserves the rule path. The paired independent comparison favored the retrained hybrid for micro evidence F1 and exact invoices, although XGBoost delivered higher evidence precision and fewer null-slot errors. [Independent comparison](../session11/README.md)
3. **Neural and Transformer comparisons.** The project compared tree ensembles, neural ranking, frozen LayoutLM embeddings and parameter-efficient fine-tuning. Standalone LayoutLM embedding heads lagged the manual comparator. The combined frozen encoder had mixed diagnostic results and did not expand the evidence ceiling of the shared OCR candidate set. The encoder process also had a peak RSS above 1 GiB in the pilot. [Embeddings](../session09/README.md) · [Fine-tuning](../session09b/README.md)
4. **Multimodal recovery.** Paddle increased candidate recall on a selected paired cohort, especially for degraded JPEGs. The conservative fallback stayed off because it did not meet the preregistered precision and support criteria. The SmolVLM investigation explored direct image extraction and its failure modes without replacing the primary OCR pipeline. [Multimodal experiments](../session10/README.md) · [Paddle decision](../session11/README.md)

## Product decisions

- **One coordinate frame.** A previous design could have delegated PDF rendering to a browser viewer and TIFF conversion to a separate library. This release uses a bounded backend raster for both OCR geometry and preview. The browser places the evidence box relative to the image itself, so padding and zoom do not shift it.
- **Abstentions remain visible.** In the synthetic PDF sample the supplier is visually legible but the model abstains. A reviewer can leave it blank or correct it. The application neither fills missing values arithmetically nor marks candidates as verified automatically.
- **Review and export have separate provenance.** Editing resets verification. The backend of the web application verifies a signature over the original extraction, validates the seven review fields and confirmation, and keeps original evidence separate from the corrected value. The checks establish contract integrity and reviewer confirmation, not the objective truth of a reviewed value.
- **Bounded failure modes.** The UI distinguishes missing readiness from worker saturation, waits for `Retry-After`, and caps manual attempts. Document replacement aborts the current browser request and also invalidates that document generation so old callbacks cannot populate the new view.

## Demonstration

1. Open the authenticated workspace and choose **Digital PDF**. Show the readiness status, preview and constrained upload formats.
2. Extract with Tesseract. Select **Total** and zoom. Show the supplier abstention.
3. Verify all fields, including the empty supplier. Edit the total to demonstrate evidence removal and invalidation of verification. For the demo, restore the value shown on the document or explicitly describe the edit as a hypothetical correction.
4. Confirm the review and download JSON. Show the distinct original and reviewed fields. Repeat with the scanned PDF to demonstrate the same pipeline operating on pixels.
5. Close with the independent synthetic results, observed API latency, and the open real-invoice evaluation.

## Interview prompts

- Why split evaluation by invoice family? Which leakage can still survive this design?
- How do candidate recall, evidence precision, exact-invoice accuracy and coverage answer different operational questions?
- Why keep logistic ranking in production when XGBoost has higher evidence precision?
- How would you design a real-invoice study that measures error on blank fields and new suppliers?
- How would browser letterboxing distort a bounding box anchored on the viewer instead of the rendered image?
- How do bounded worker admission, manual retry and an upload deadline interact under load?
- What does the original extraction signature attest to, and what does it leave for human review?
