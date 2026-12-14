# External test of invoice-number agreement

The source is [Hyperbots Synthetic Invoice Extraction](https://huggingface.co/datasets/hyperbots-inc/synthetic-invoice-extraction), revision `d896aa34de210ab5ccd2d2730d417254e8926763`, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Hyperbots authored the synthetic HTML and reference values. The earlier ML V4 experiments used FATURA2 and the Operia generator.

Select six invoices with a purchase order and six without one for each of five layouts. Prioritize identifiers with a zero at the start of a segment, then sort by SHA-256 of document ID. Render the source HTML with script execution and remote requests disabled. Establish the reference box from the exact text range in the published HTML. Evaluate both the original raster and a 55% resize encoded as JPEG at quality 35. Report the two paired conditions individually.

Compare the frozen served extractor with the previously tested agreement rule. Run the rule only on baseline abstentions. A suggestion needs a matching normalized value in the first OCR reading and the crop. Competing supported values lead to abstention. Score exact values and spatial overlap of at least 0.35 IoU. Record new errors, correct suggestions, retained baseline outputs, purchase-order confusions and added OCR time. Set the acceptance criterion before OCR. Enable a local review trial only if at least ten distinct invoices gain a grounded suggestion, with zero new wrong or ungrounded suggestions across both capture conditions. The paired images count once toward that minimum.

The fixture manifest and individual candidates stay local. Published results may include corpus IDs and aggregate counts.
