# Next.js integration

Send the raw PDF or image from a server-side Route Handler to `POST /v1/extract` with `Authorization: Bearer <token>` and `Content-Type: application/octet-stream` or the source MIME. Keep the token in a server-only variable. Authenticate the caller on the Next.js side before forwarding. Preserve the upstream status and generated `X-Request-ID`. Use a streaming request with an upstream-compatible body limit. Render 413 as file too large, 415 as unsupported upload media, 422 as an invalid document or unavailable route, and 503 or 504 as a retryable service condition. Avoid sending raw file bodies to application logging or telemetry.

Use the default OCR route for the review screen. Preserve monetary fields as strings and render null as an abstention with the supplied reason. Every field with a value is in state `review_required`. Display scores only if needed and label them as uncalibrated. Keep user confirmation separate from extraction. Do not auto-submit financial decisions.

## Overlay evidence

The response uses the top-left canonical page frame, width 760 and height 510. For a displayed page rectangle with origin `(left, top)` and content dimensions `(W, H)`, map each point by
`x_display = left + x_canonical * W / 760` and
`y_display = top + y_canonical * H / 510`.
Transform both corners and use their difference for overlay width and height. Use the actual page content rectangle after letterboxing, zoom and margins. Do not use the viewer element's full width if the image occupies only part of it.

Apply image EXIF orientation before mapping. For PDF.js, use the displayed page viewport with the PDF's page rotation and crop box, and use its CSS dimensions rather than the canvas backing pixels. OCR deskew is used for grouping internally and evidence is mapped back to the input page. Treat any extra user rotation as a transform of both page and overlay. A recommended integration smoke test places a box over `27.00` in the Session 12 digital and scanned fixtures at two zoom levels.
