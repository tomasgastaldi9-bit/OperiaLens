# Operia Lens logistic-v3.1

The frozen Session 11 regression head ranks candidates after Tesseract recognition and deterministic candidate generation. The hybrid preserves unique rule answers and uses the head when the rules abstain. The frozen score cutoff is 0.65 with a 0.15 margin between distinct values. Scores express the model's ranking and are uncalibrated.

Intended inputs are single-page English invoices in USD or EUR. The contract returns seven fields with original-page evidence, abstentions and mandatory review. The synthetic V3 test previously reported 76.58% micro evidence F1, 90.10% evidence precision and 66.59% evidence recall. The serving implementation did not evaluate that test again. Real accuracy, calibration and resilience to shifts in suppliers, layout, language and scan quality remain unverified.

Low-quality OCR can make a value unreachable. A valid candidate can also lose to a different candidate or trigger abstention. The service leaves such cases for review, and only observed fields are returned. Native PDF is experimental and PaddleOCR shadow is excluded from the primary decision. Intended users should review value and evidence together. This release is suitable for a review interface prototype.

[Registry entry](registry/logistic-v3.1.json) · [Historical evaluation](../session11/README.md) · [Real-invoice protocol](../session12/PROTOCOL.md)
