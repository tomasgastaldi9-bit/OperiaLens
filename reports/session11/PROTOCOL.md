# Session 11 experimental protocol

Starting revision `1d39eac9f67cf2e7d6685b9a51d2b2358ca0cff1`. The deployment reference is the frozen session-6.1 Tesseract and logistic hybrid. PaddleOCR contributes shadow evidence and candidates. SmolVLM stays archived. The V2 pilot and historical validation artifacts stay immutable.

## Hypotheses and decision criteria

1. More original invoices and training families can improve the logistic head on structurally distinct families. Compare models on the same fields and preserve all abstentions.
2. The dual-engine candidate union can expand the evidence ceiling, especially for JPEG. A larger ceiling alone does not qualify a decision policy.
3. Only a Paddle fallback with at least 12 development additions across at least four training families and at least 95% evidence precision can be selected. Compare exact-anchor and cross-engine agreement gates on training OOF abstentions. Prefer correct additions, then precision. Report validation descriptively with the chosen policy. Existing primary outputs take precedence. If no gate qualifies, fallback remains off.

## Sampling, fits and result boundaries

Generate all 1,000 originals and five variants each. Materialize 600 training and 200 validation originals first, with families 0–17 and 18–23. Families 24–29 are reserved until the final seal.

On the two-CPU executor, session 10 measured about 0.51 s per Tesseract pipeline page and 3.80 s per Paddle page. Full 5,000-page OCR per engine would exceed the bounded run budget. Before any generation, fix a reduced, deterministic, family-stratified OCR cohort. Tesseract processes the first four originals per training family, the first three per validation family, and the first four per test family, with all five profiles (360/90/120 images). Paddle processes JPEG of the first original of each training family, clean and JPEG of the first original of each validation family, and clean and JPEG of the first two originals of each test family (18/12/24 images). Original order means generation slot order inside each family. Comparisons with Paddle use paired pages. The full dataset remains generated and versioned; conclusions concern the specified OCR cohort.

Train only the logistic head with 143 manual and geometry features at fixed C=0.3, XGBoost with the original features and fixed session-7 configuration 1, and Random Forest with original features and fixed session-7 configuration 1. Their data-dependent transforms are fitted only on training. Use the established five folds grouped by family (seed 6) for out-of-fold (OOF) predictions. Select a logistic and XGBoost policy by the session-6.1 grid with pooled training OOF macro value F1, then evidence F1. Use the conservative rules-first precision-floor policy for the logistic and Random Forest hybrids over training OOF. Family-held validation is used for descriptive checks and learning curves, never to refit or choose settings. The historic hybrid remains a frozen comparator and uses its original trained weights.

Learning curves use nested seeded original prefixes at two or four originals per family over 6, 12 and 18 training families. Fix family order with seed 1100. Compare 6×2 vs 6×4 for within-family examples and 6×4 vs 12×2 for diversity at matched sample count. Train logistic with fixed C and use the full-development OOF standalone policy on all curve variants.

## Test gate and reporting

Before test images are generated, commit and verify GitHub SHA for dataset and decision protocol, frozen development policies, fitted model artifacts, transform hashes, inference code and software pins. Test generation requires that seal SHA and verifies the remote contains it and the frozen file hashes match. Only then score reserved families. Changes based on test require a new independent cohort.

Report micro/macro CER and WER, candidate ceiling, macro and micro value/evidence F1, evidence precision/recall, value accuracy, exact invoices, coverage, abstentions, null-slot errors, paired Paddle recoveries, timing and peak RSS. Slice by field, family, profile and tree-free image quality metadata. Candidate success needs the correct normalized value and an evidence IoU of at least .35. Deduplicate by field/value/evidence while retaining engine witnesses. Do not compare cross-engine confidence scores. Bootstrap paired test differences over families and over originals separately (1,000 draws with seed 1101). Six families yield unstable family intervals and the original bootstrap ignores between-family uncertainty. Report these as sensitivity intervals on a synthetic cohort. Future real invoice evaluation needs a new preregistered reference set.
