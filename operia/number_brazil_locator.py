"""Experimental DANFE and DANFSe invoice-number regions and corroborated OCR."""
import re
from math import ceil
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

from operia.dataset import SIZE, transform
from operia.invoice_io import canonical, canonical_box
from operia.number_edge_guard import RIGHT_MARGIN
from operia.number_localized import fold
from operia.ocr import recognize
from operia.pilot import overlap
from operia.public_invoice_benchmark import evidence, located_rows

TITLE = re.compile(r"(?<!\w)danfs-?e\b|(?<!\w)danfe\b")
DANFE_NUMBER = re.compile(r"(?<!\w)(?:numero(?:\s+da\s+nf-?e)?|numerl)(?!\w)")
DANFE_SHORT_NUMBER = re.compile(r"n\.?o[.:]?")
DANFE_GROUPED_NUMBER = re.compile(r"[0-9]{3}(?:\.[0-9]{3}){2}")
SERVICE_NUMBER = re.compile(r"(?<!\w)(?:numero\s+(?:da\s+)?|n[.o]+\s+da\s+)nfs-?e(?!\w)")
SERIES = re.compile(r"(?<!\w)serie(?!\w)")
SERVICE_NEIGHBOR = re.compile(r"(?<!\w)(?:competencia|data\s+e\s+hora)(?!\w)")
SERVICE_NFSE = re.compile(r"(?<!\w)nfs-?e\b")
SERVICE_BELOW = re.compile(r"(?<!\w)(?:numero\s+d[ao]\s+dps|emitente\s+da\s+nfs-?e)(?!\w)")
ACCESS_KEY = re.compile(r"(?<!\w)chave\s+de\s+acesso(?!\w)")
HEADER_HINT = re.compile(r"(?<![a-z])(?:danfs?-?e\b|nfs-?e\b|numerl|chave\s+de\s+acesso(?![a-z]))")
AUTHENTICITY = re.compile(r"\bconsulta\s+de\s+autenticidade\b")
PORTAL_NOTICE = re.compile(r"\bconsulta\s+de\s+autenticidade\s+no\s+portal\s+nacional\b")
PORTAL_NAME = re.compile(r"\bportal\s+nacional\b")
PORTAL_HEADER_HINT = re.compile(r"\bno\s+portal\b|\bou\s+no\s+site\s+da\s+sefaz\b")
DANFE_SUBTITLE = re.compile(r"\bdocumento\s+auxiliar\b")
FISCAL_DOMAIN = re.compile(r"\bnfe[.,]\s*fazenda[.,]\s*gov[.,]\s*br\b")
BUDGET_SECONDS = 5
EXTRACTION_CUTOFF = 22
BORDER = 16
SCALE = 3


def matches(text, spans, pattern):
    return [evidence(spans, *match.span()) for match in pattern.finditer(text)]


def horizontal_cell(anchor, neighbor):
    _, top, right, bottom = anchor
    height = bottom - top
    if neighbor[0] <= right + 2 * height:
        return None
    return [right + .5 * height, top - .27 * height, neighbor[0] - .6 * height, bottom + .25 * height]


def vertical_cell(anchor, neighbor, below, *, restored=False):
    left, _, right, bottom = anchor
    height = bottom - anchor[1]
    if neighbor[0] <= right or not .8 * height <= below[1] - bottom <= 8 * height:
        return None
    upper_margin, lower_margin = (.10, .25) if restored else (.22, .55)
    return [left - .6 * height, bottom + upper_margin * height, min(left + 26 * height, neighbor[0] - height),
            min(below[1] - lower_margin * height, bottom + 3.4 * height)]


def danfe_vertical_regions(rows, titles, access):
    series_labels = [box for text, spans in rows for box in matches(text, spans, SERIES)]
    regions = []
    for _, spans in rows:
        words = [word for _, _, word in spans]
        for index, marker in enumerate(words[:-1]):
            if not DANFE_SHORT_NUMBER.fullmatch(fold(marker["text"])):
                continue
            following = words[index + 1:index + 3]
            if fold(following[0]["text"]) == "o":
                following = following[1:]
            if not digit_word(following[:1], "danfe", 55):
                continue
            marker_left, _, marker_right, _ = marker["image_box"]
            left, top, right, bottom = following[0]["image_box"]
            height = max(1, bottom - top)
            if not 0 <= left - marker_right <= 3 * height:
                continue
            # The printed receipt can have its own Nº and Série above the DANFE title.
            if not any(title[3] < top <= title[3] + 14 * height
                       and left - 2 * height <= (title[0] + title[2]) / 2 <= right + 2 * height
                       and any(key[0] > right and title[1] <= key[1] <= bottom + 2 * height for key in access)
                       for title in titles):
                continue
            stops = [series[1] for series in series_labels
                     if abs(series[0] - marker_left) <= 2 * height and 0 < series[1] - bottom <= 4 * height]
            if len(stops) == 1:
                regions.append([max(marker_right, left - .6 * height), top - .4 * height,
                                right + .7 * height, min(bottom + .4 * height, stops[0] - .12 * height)])
    return regions


def danfe_unlabeled_regions(rows, titles, access):
    series_labels = [box for text, spans in rows for box in matches(text, spans, SERIES)]
    regions = []
    for _, spans in rows:
        words = [word for _, _, word in spans]
        for index, word in enumerate(words):
            if word["confidence"] < 70 or not DANFE_GROUPED_NUMBER.fullmatch(word["text"]):
                continue
            left, top, right, bottom = word["image_box"]
            height = max(1, bottom - top)
            if index and left - words[index - 1]["image_box"][2] <= 2 * height:
                continue
            # Require the main title and the column to its right, since the receipt can also print Série.
            if not any(title[3] < top <= title[3] + 14 * height
                       and left <= (title[0] + title[2]) / 2 <= right
                       and any(key[0] > right and title[1] <= key[1] <= bottom for key in access)
                       for title in titles):
                continue
            stops = [series[1] for series in series_labels
                     if abs(series[0] - left) <= 2 * height and 0 < series[1] - bottom <= 4 * height]
            if len(stops) == 1:
                regions.append([left - .6 * height, top - .4 * height,
                                right + .7 * height, min(bottom + .4 * height, stops[0] - .12 * height)])
    return regions


def inspect_header(tokens, *, restored_service=False):
    rows = [(fold(text), spans) for text, spans in located_rows(tokens)]
    titles = [(match[0].replace("-", ""), evidence(spans, *match.span()))
              for text, spans in rows for match in TITLE.finditer(text)]
    formats = {kind for kind, box in titles if box[1] < .15 * SIZE[1]}
    if len(formats) != 1:
        return len(formats) > 1, None
    kind = formats.pop()
    access = [box for text, spans in rows for box in matches(text, spans, ACCESS_KEY)]
    pattern = DANFE_NUMBER if kind == "danfe" else SERVICE_NUMBER
    anchors = [(index, box) for index, (text, spans) in enumerate(rows) for box in matches(text, spans, pattern)
               if box[1] < .265 * SIZE[1]]
    if kind == "danfe" and not anchors and access:
        main_titles = [box for label, box in titles if label == kind and box[1] < .15 * SIZE[1]]
        regions = danfe_vertical_regions(rows, main_titles, access) or danfe_unlabeled_regions(rows, main_titles, access)
        if len(regions) == 1:
            left, top, right, bottom = regions[0]
            if 0 < left < right < SIZE[0] - RIGHT_MARGIN and 0 < top < bottom < SIZE[1]:
                return False, (kind, regions[0])
        return len(regions) > 1, None
    if len(anchors) != 1 or not access:
        return len(anchors) > 1, None
    index, anchor = anchors[0]
    text, spans = rows[index]
    region = None
    if kind == "danfe":
        neighbors = [box for box in matches(text, spans, SERIES) if box[0] > anchor[2]]
        if len(neighbors) == 1:
            region = horizontal_cell(anchor, neighbors[0])
    elif any(box[3] < anchor[1] for box in access):
        neighbors = [box for box in matches(text, spans, SERVICE_NEIGHBOR) if box[0] > anchor[2]]
        following = [box for next_text, next_spans in rows[index + 1:]
                     for box in matches(next_text, next_spans, SERVICE_BELOW)
                     if abs(box[0] - anchor[0]) <= 2 * (anchor[3] - anchor[1])]
        if neighbors and following:
            region = vertical_cell(anchor, min(neighbors), min(following, key=lambda box: box[1]),
                                   restored=restored_service)
    if region is None:
        return False, None
    left, top, right, bottom = region
    if 0 < left < right < SIZE[0] - RIGHT_MARGIN and 0 < top < bottom < SIZE[1]:
        return False, (kind, region)
    return False, None


def locate_number_region(tokens):
    return inspect_header(tokens)[1]


def isolate_word(raster, region, *, service_band=False):
    left, top, right, bottom = [
        round(coordinate * pixels / canonical_size)
        for coordinate, pixels, canonical_size in zip(region, raster.size * 2, SIZE * 2, strict=True)
    ]
    roi = np.asarray(raster.crop((left, top, right, bottom)).convert("L")).copy()
    if min(roi.shape) < 5:
        return None
    # Table rules span almost the entire cell height or width. Remove them before reading.
    ink = (roi < 160).astype(np.uint8)
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(3, ceil(.91 * roi.shape[0])), 1), np.uint8))
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(3, ceil(.86 * roi.shape[1]))), np.uint8))
    roi[(vertical | horizontal) != 0] = 255
    ink = roi < 160
    if service_band:
        # Keep the line immediately below the label when a blank gap separates later text.
        occupied = ink.any(axis=1)
        start = next((i for i in range(1, min(4, len(occupied))) if occupied[i]), None)
        if occupied[0] or start is None:
            return None
        stop = next((i for i in range(start + 4, min(start + 13, len(occupied) - 1))
                     if not occupied[i:i + 2].any()), None)
        if stop is None:
            return None
        roi, ink = roi[:stop + 1], ink[:stop + 1]
    ys, xs = np.nonzero(ink)
    if not len(xs):
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    # A word touching a crop boundary may be incomplete.
    if x0 < 2 or x1 > roi.shape[1] - 2 or y0 == 0 or y1 == roi.shape[0]:
        return None
    word = Image.fromarray(roi[y0:y1, x0:x1])
    padded = ImageOps.expand(word.resize((word.width * SCALE, word.height * SCALE), Image.Resampling.LANCZOS),
                             border=BORDER, fill=255)
    return padded, (left + x0, top + y0)


def digit_word(tokens, kind, confidence, *, confirming=False):
    if len(tokens) != 1 or tokens[0]["confidence"] < confidence:
        return None
    text = tokens[0]["text"]
    if confirming:
        text = text.rstrip(".,;")
    if kind == "danfe" and re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{3}){1,2}", text):
        text = text.replace(".", "")
    maximum = 9 if kind == "danfe" else 13
    return text if re.fullmatch(rf"[0-9]{{1,{maximum}}}", text) else None


def binarize_word(word):
    _, binary = cv2.threshold(np.asarray(word), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return Image.fromarray(binary)


def confirm_focused_digits(word, read, first, second, binary_read):
    binary = binary_read if binary_read is not None else read(binarize_word(word), 10)
    number = digit_word(binary, "danfe", 55)
    if not number or len(number) != 9:
        return None
    previous = (digit_word(tokens, "danfe", 25, confirming=True) for tokens in (first, second))
    if any(value and len(value) == 9 and value != number for value in previous):
        return None
    # Dilating the light background trims faint edges from the enlarged dark glyphs.
    thinned = Image.fromarray(cv2.dilate(np.asarray(word), np.ones((2, 2), np.uint8)))
    thin = read(thinned, 7)
    return (number, binary, thin) if digit_word(thin, "danfe", 55) == number else None


def reread_region(raster, kind, region, read, *, jpeg_confirmation=False, focused_danfe=False, service_band=False):
    isolated = isolate_word(raster, region, service_band=True) if service_band else isolate_word(raster, region)
    if isolated is None:
        return None
    word, origin = isolated
    first = read(word, 7)
    number = digit_word(first, kind, 55)
    if number is None and not focused_danfe:
        return None
    if service_band:
        # The synthetic white border must not dominate the threshold histogram.
        glyph = word.crop((BORDER, BORDER, word.width - BORDER, word.height - BORDER))
        second = read(ImageOps.expand(binarize_word(glyph), border=BORDER, fill=255), 10)
    else:
        second = read(word, 8)
    confirmed = digit_word(second, kind, 55 if service_band else 25, confirming=True)
    binary = None
    corroboration = second
    if number and confirmed is None and jpeg_confirmation and first[0]["confidence"] >= 70:
        binary = corroboration = read(binarize_word(word), 10)
        confirmed = digit_word(binary, kind, 55, confirming=True)
    if number is None or confirmed != number:
        pair = confirm_focused_digits(word, read, first, second, binary) if focused_danfe else None
        if pair is None:
            return None
        number, first, corroboration = pair

    def projected(token):
        return canonical_box([origin[i % 2] + (coord - BORDER) / SCALE for i, coord in enumerate(token["box"])],
                             *raster.size)

    a, b = projected(first[0]), projected(corroboration[0])
    if a and b and overlap(a, b) and SIZE[0] - a[2] > RIGHT_MARGIN:
        return {"value": number, "box": a}
    return None


def brazil_header_hint(tokens):
    header = [token for token in tokens if token["image_box"][1] < .27 * SIZE[1]]
    return any(HEADER_HINT.search(fold(text)) for text, _ in located_rows(header))


def service_header_hint(tokens):
    header = [token for token in tokens if token["image_box"][1] < .15 * SIZE[1]]
    titles = [(match[0].replace("-", ""), evidence(spans, *match.span()))
              for text, spans in located_rows(header) for match in TITLE.finditer(fold(text))]
    return ({kind for kind, _ in titles} == {"danfse"}
            and any(box[1] < .06 * SIZE[1] for _, box in titles))


def service_header_probe_hint(tokens):
    header = [token for token in tokens if token["image_box"][1] < .15 * SIZE[1]]
    return any(SERVICE_NFSE.search(text) and SERVICE_NEIGHBOR.search(text)
               for text in (fold(row) for row, _ in located_rows(header)))


def header_formats(tokens):
    return {match[0].replace("-", "") for text, spans in located_rows(tokens)
            for match in TITLE.finditer(fold(text)) if evidence(spans, *match.span())[1] < .15 * SIZE[1]}


def service_row_slanted(tokens):
    for text, spans in located_rows(tokens):
        line = fold(text)
        for x, _, right, bottom in matches(line, spans, SERVICE_NUMBER):
            slopes = [(neighbor[3] - bottom) / SIZE[1] / ((neighbor[0] - x) / SIZE[0])
                      for neighbor in matches(line, spans, SERVICE_NEIGHBOR)
                      if neighbor[0] > right and neighbor[0] - x >= .12 * SIZE[0]]
            # Both neighboring headings must corroborate the direction of the local skew.
            if len(slopes) >= 2 and (all(.003 <= s <= .04 for s in slopes)
                                    or all(-.04 <= s <= -.003 for s in slopes)):
                return True
    return False


def danfe_jpeg_hint(tokens):
    header = [token for token in tokens if token["image_box"][1] < .27 * SIZE[1]]
    text = " ".join(fold(row) for row, _ in located_rows(header))
    return bool(
        (AUTHENTICITY.search(text) and (FISCAL_DOMAIN.search(text) or PORTAL_NAME.search(text)))
        or (SERIES.search(text) and any(DANFE_GROUPED_NUMBER.fullmatch(token["text"]) for token in header))
    )


def danfe_portal_hint(tokens):
    right_header = [token for token in tokens if token["image_box"][0] > .55 * SIZE[0]
                    and .10 * SIZE[1] < token["image_box"][1] < .20 * SIZE[1]]
    return any(PORTAL_HEADER_HINT.search(fold(text)) for text, _ in located_rows(right_header))


def focused_danfe_tokens(raster, read, *, fractions=(.32, .065, .90, .245), thin=False):
    # Keep the main column and the neighboring verification text, excluding the upper receipt.
    box = [round(fraction * raster.size[i % 2]) for i, fraction in enumerate(fractions)]
    crop = raster.crop(box)
    scale = 3
    enlarged = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)
    if thin:
        enlarged = Image.fromarray(cv2.dilate(np.asarray(enlarged), np.ones((2, 2), np.uint8)))
    tokens = read(enlarged, 11)
    projected = [{**token, "box": [coordinate + scale * box[i % 2] for i, coordinate in enumerate(token["box"])]}
                 for token in tokens]
    return canonical(projected, raster.width * scale, raster.height * scale)


def danfe_fiscal_neighbors(rows, pattern):
    notices = [box for text, spans in rows for box in matches(text, spans, pattern)]
    domains = [box for text, spans in rows for box in matches(text, spans, FISCAL_DOMAIN)]
    return [notice for notice in notices if any(
        notice[0] - (notice[3] - notice[1]) <= domain[0] <= notice[2] + (notice[3] - notice[1])
        and 0 < domain[1] - notice[1] <= 4 * (notice[3] - notice[1]) for domain in domains
    )]


def focused_danfe_region(tokens, *, marked=False):
    rows = [(fold(text), spans) for text, spans in located_rows(tokens)]
    titles = [(m[0].replace("-", ""), evidence(spans, *m.span())) for text, spans in rows for m in TITLE.finditer(text)]
    if {kind for kind, _ in titles} != {"danfe"}:
        return None
    anchors = [box for _, box in titles]
    if marked:
        subtitles = [box for text, spans in rows for box in matches(text, spans, DANFE_SUBTITLE)]
        anchors = [title for title in anchors if any(
            subtitle[0] <= (title[0] + title[2]) / 2 <= subtitle[2]
            and 0 <= subtitle[1] - title[3] <= 3 * (title[3] - title[1]) for subtitle in subtitles
        )]
        regions = danfe_vertical_regions(rows, anchors, danfe_fiscal_neighbors(rows, PORTAL_NOTICE))
    else:
        regions = danfe_unlabeled_regions(rows, anchors, danfe_fiscal_neighbors(rows, AUTHENTICITY))
    if len(regions) == 1:
        left, top, right, bottom = regions[0]
        if 0 < left < right < SIZE[0] - RIGHT_MARGIN and 0 < top < bottom < SIZE[1]:
            return regions[0]
    return None


def reread_marked_danfe(raster, read):
    region = locate_marked_jpeg(raster, read)
    if region is not None:
        candidate = reread_region(raster, "danfe", region, read, jpeg_confirmation=True, focused_danfe=True)
        if candidate and len(candidate["value"]) == 9:
            return candidate
    return None


def reread_focused_danfe(raster, read, *, marked_first=False, marked_tried=False):
    if not 1.25 <= raster.height / raster.width <= 1.65:
        return None
    if marked_first:
        candidate = reread_marked_danfe(raster, read)
        if candidate is not None:
            return candidate
    region = focused_danfe_region(focused_danfe_tokens(raster, read))
    if region is not None:
        candidate = reread_region(raster, "danfe", region, read, jpeg_confirmation=True, focused_danfe=True)
        if candidate is not None:
            return candidate
    if not marked_first and not marked_tried:
        return reread_marked_danfe(raster, read)
    return None


def locate_marked_jpeg(raster, read):
    tokens = focused_danfe_tokens(raster, read, fractions=(.32, .079, .99, .225), thin=True)
    return focused_danfe_region(tokens, marked=True)


def restore_service_crop(crop, *, iterations=4):
    """Recover narrow strokes with a bounded Richardson–Lucy update."""
    ink = (255 - np.asarray(crop, dtype=np.float32)) / 255
    estimate = np.maximum(ink, .0001)
    for _ in range(iterations):
        blurred = cv2.GaussianBlur(estimate, (0, 0), .65)
        ratio = ink / np.maximum(blurred, .0001)
        estimate *= cv2.GaussianBlur(ratio, (0, 0), .65)
    return Image.fromarray(np.rint(255 * (1 - np.clip(estimate, 0, 1))).astype(np.uint8))


def reread_small_service_header(raster, read):
    crop = raster.crop((0, 0, raster.width, ceil(.182 * raster.height)))
    for scale in (2, 3):
        image = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)
        if scale == 3:
            image = image.filter(ImageFilter.UnsharpMask(radius=1.5, percent=180, threshold=2))
        tokens = canonical(read(image, 11), raster.width * scale, raster.height * scale)
        ambiguous, location = inspect_header(tokens)
        if ambiguous or (location and location[0] != "danfse"):
            return None
        if location:
            return reread_region(raster, *location, read, service_band=True)

    restored = restore_service_crop(crop)
    image = restored.resize((crop.width * 3, crop.height * 3), Image.Resampling.LANCZOS)
    tokens = canonical(read(image, 6), raster.width * 3, raster.height * 3)
    ambiguous, location = inspect_header(tokens, restored_service=True)
    if ambiguous or location is None or location[0] != "danfse":
        return None
    if location[1][3] > crop.height / raster.height * SIZE[1]:
        return None
    enhanced = raster.copy()
    enhanced.paste(restored, (0, 0))
    return reread_region(enhanced, *location, read, jpeg_confirmation=True)


def locate_and_read(raster, *, extraction_started=None, jpeg_confirmation=False, focused_only=False, marked_first=False,
                    page_location=None, service_header=False, deskew_matrix=None, probe_service=False,
                    small_service_header=False, recovery_deadline=None, service_page_location=None):
    """Use header labels, not page-OCR number tokens, to choose a reread region."""
    deadline = perf_counter() + BUDGET_SECONDS
    if extraction_started is not None:
        deadline = min(deadline, extraction_started + EXTRACTION_CUTOFF)
    if recovery_deadline is not None:
        deadline = min(deadline, recovery_deadline)
    if (deskew_matrix is not None and jpeg_confirmation and perf_counter() < deadline
            and (not probe_service or 1.25 <= raster.height / raster.width <= 1.65)):
        matrix = np.asarray(deskew_matrix, dtype=np.float64)
        corrected = Image.fromarray(cv2.warpPerspective(np.asarray(raster), matrix, raster.size, borderValue=255))
        candidate = locate_in_raster(corrected, deadline, jpeg_confirmation=True, service_header=True,
                                     verify_service_header=probe_service)
        if candidate is not None:
            box = project_original_box(candidate["box"], raster.size, np.linalg.inv(matrix))
            if box is not None and perf_counter() < deadline:
                return {**candidate, "box": box}
    return locate_in_raster(raster, deadline, jpeg_confirmation=jpeg_confirmation, focused_only=focused_only,
                            marked_first=marked_first, page_location=page_location, service_header=service_header,
                            small_service_header=small_service_header, service_page_location=service_page_location,
                            service_photo=deskew_matrix is None and jpeg_confirmation and not small_service_header)


def project_original_box(box, raster_size, inverse):
    pixels = [value * dim / axis for value, dim, axis in zip(box, raster_size * 2, SIZE * 2, strict=True)]
    left, top, right, bottom = transform([{"box": pixels}], inverse)[0]["box"]
    if not (0 <= left < right <= raster_size[0] and 0 <= top < bottom <= raster_size[1]):
        return None
    projected = canonical_box((left, top, right, bottom), *raster_size)
    return projected if projected and SIZE[0] - projected[2] > RIGHT_MARGIN else None


def locate_in_raster(raster, deadline, *, jpeg_confirmation=False, focused_only=False, marked_first=False,
                     page_location=None, service_header=False, verify_service_header=False, small_service_header=False,
                     service_page_location=None, service_photo=False):
    if perf_counter() >= deadline:
        return None
    try:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "region.png"
            cached_reads = {}
            compact_size = (raster.width * 2, ceil(.182 * raster.height) * 2) if small_service_header else None

            def read(image, psm):
                # The fallback can reuse the first compact scan as well as isolated word reads.
                cacheable = psm in (7, 8, 10) or (psm == 11 and image.size == compact_size)
                key = (psm, image.mode, image.size, image.tobytes()) if cacheable else None
                if key in cached_reads:
                    return cached_reads[key]
                image.save(path)
                tokens = recognize(path, psm=psm, dpi=300, timeout=max(0, deadline - perf_counter()))["tokens"]
                if key is not None:
                    cached_reads[key] = tokens
                return tokens

            if service_page_location is not None:
                candidate = reread_region(raster, "danfse", service_page_location, read)
                if candidate is not None and perf_counter() < deadline:
                    return candidate

            if small_service_header:
                candidate = reread_small_service_header(raster, read)
                if candidate is not None and perf_counter() < deadline:
                    return candidate

            if focused_only:
                candidate = reread_focused_danfe(raster, read, marked_first=marked_first)
                return candidate if perf_counter() < deadline else None

            marked_tried = (jpeg_confirmation and marked_first and not service_header and page_location is None
                            and 1.25 <= raster.height / raster.width <= 1.65)
            if marked_tried:
                candidate = reread_marked_danfe(raster, read)
                if candidate is not None and perf_counter() < deadline:
                    return candidate

            # A recognized DANFSe title at the top identifies the compact national header.
            compact = service_header and 1.25 <= raster.height / raster.width <= 1.65
            photo_band = service_photo and raster.width <= 1200 and 1.25 <= raster.height / raster.width <= 1.65
            scans = (.182, .285) if compact else (.285,)
            compact_detection = None
            compact_without_region = False
            for fraction in scans:
                clipped = raster.crop((0, 0, raster.width, ceil(fraction * raster.height)))
                enlarged = clipped.resize((clipped.width * 2, clipped.height * 2), Image.Resampling.LANCZOS)
                detections = {}
                photo_regions = []
                service_reads = 0
                cross_check = jpeg_confirmation and fraction == .285 and compact_detection is not None
                photo_wide_first = photo_band and fraction == .285 and compact_without_region
                modes = (6, 11) if photo_wide_first or (cross_check and compact_detection[0] == 11) else (11, 6)
                for psm in modes:
                    tokens = canonical(read(enlarged, psm), raster.width * 2, raster.height * 2)
                    if verify_service_header:
                        formats = header_formats(tokens)
                        if "danfe" in formats:
                            return None
                        service_reads += formats == {"danfse"}
                    ambiguous, location = inspect_header(tokens)
                    if ambiguous:
                        return None
                    if location is not None:
                        detections[psm] = location
                        if photo_band and location[0] == "danfse" and service_row_slanted(tokens):
                            photo_regions.append(location[1])
                    if photo_wide_first and psm == 6 and location and location[0] == "danfse":
                        # After two compact misses, the wide block read can confirm the cell on its own.
                        candidate = reread_region(raster, *location, read, jpeg_confirmation=True)
                        if candidate is not None and perf_counter() < deadline:
                            return candidate
                        if photo_regions and isolate_word(raster, location[1]) is None:
                            photo_band = False
                            photo_regions.clear()
                            candidate = reread_region(raster, *location, read, service_band=True)
                            if candidate is not None and perf_counter() < deadline:
                                return candidate
                    if (cross_check and psm == modes[0] and location and location[0] == "danfse"
                            and overlap(location[1], compact_detection[1])):
                        candidate = reread_region(raster, *location, read, jpeg_confirmation=True)
                        if candidate is not None and perf_counter() < deadline:
                            return candidate
                    if psm == 11 and page_location and location and location[0] == "danfe" and overlap(location[1], page_location):
                        candidate = reread_region(raster, *location, read)
                        if (candidate and len(candidate["value"]) == 9 and overlap(candidate["box"], page_location)
                                and perf_counter() < deadline):
                            return candidate
                kinds = {kind for kind, _ in detections.values()}
                if len(kinds) > 1:
                    return None
                if (fraction < .285 or verify_service_header) and kinds - {"danfse"}:
                    continue
                ordered = [detections[psm] for psm in (11, 6) if psm in detections]
                regions = ordered if len(ordered) != 2 or ordered[0] != ordered[1] else ordered[:1]
                for location in regions:
                    candidate = reread_region(raster, *location, read)
                    if candidate is not None and perf_counter() < deadline:
                        return candidate
                if jpeg_confirmation:
                    alternatives = [candidate for location in regions
                                    if (candidate := reread_region(raster, *location, read, jpeg_confirmation=True))]
                    if alternatives and perf_counter() < deadline:
                        first = alternatives[0]
                        if all(item["value"] == first["value"] and overlap(item["box"], first["box"])
                               for item in alternatives[1:]):
                            return first
                for region in photo_regions:
                    if isolate_word(raster, region) is None:
                        photo_band = False
                        candidate = reread_region(raster, "danfse", region, read, service_band=True)
                        if candidate is not None and perf_counter() < deadline:
                            return candidate
                        break
                if fraction < .285:
                    # A verified compact cell that fails rereading is not a reason to retry a wider corrected scan.
                    if verify_service_header and (service_reads != 2 or ordered):
                        return None
                    if len(ordered) == 2 and overlap(ordered[0][1], ordered[1][1]):
                        return None
                    if len(detections) == 1:
                        psm, (_, region) = next(iter(detections.items()))
                        compact_detection = psm, region
                    compact_without_region = not detections
            if jpeg_confirmation and not service_header:
                candidate = reread_focused_danfe(raster, read, marked_tried=marked_tried)
                if candidate is not None and perf_counter() < deadline:
                    return candidate
    except (OSError, SubprocessError):
        return None
    return None
