"""Confirm an invoice identifier using one exact Tesseract word and its evidence."""
import re
from subprocess import SubprocessError

from operia.date_reread import CROP_BORDER, CROP_SCALE, crop_bounds, date_crop
from operia.invoice_io import canonical_box
from operia.ml_v4_candidates import crop_value, read_crop

LABEL = re.compile(
    r"(?:(?:invoice(?:\s+(?:no\.?|number|id))?|no\.?|number|id)\s*[#:;]?|[#:;])?",
    re.IGNORECASE,
)


def matching_word(tokens, expected):
    # Only a complete token may corroborate the candidate. A line containing
    # another identifier or text after the number remains ambiguous.
    if crop_value("invoice_number", expected) != expected:
        return None
    if not tokens or crop_value("invoice_number", tokens[-1]["text"]) != expected:
        return None
    prefix = " ".join(word["text"] for word in tokens[:-1]).strip()
    if not LABEL.fullmatch(prefix):
        return None
    return tokens[-1]


def contained(box, anchor):
    left, top, right, bottom = box
    x0, y0, x1, y1 = anchor
    intersection = max(0, min(right, x1)-max(left, x0)) * max(0, min(bottom, y1)-max(top, y0))
    return intersection >= .8 * (right-left) * (bottom-top)


def confirmation_from_tokens(tokens, candidate, bounds, size):
    word = matching_word(tokens, candidate["value"])
    if word is None:
        return None
    left, top, right, bottom = bounds
    x0, y0, x1, y1 = [(coordinate-CROP_BORDER)/CROP_SCALE for coordinate in word["box"]]
    if x0 < 0 or y0 < 0 or x1 > right-left or y1 > bottom-top:
        return None
    box = canonical_box((left+x0, top+y0, left+x1, top+y1), *size)
    if box is None or not contained(box, candidate["box"]):
        return None
    return {"value": candidate["value"], "box": box}


def compare_confirmation(raster, candidate, *, read=read_crop):
    """Return whole-line and word-level decisions on the same OCR output."""
    if candidate is None:
        return None, None
    bounds = crop_bounds(raster.size, candidate["box"])
    if bounds is None:
        return None, None
    try:
        output = read(date_crop(raster, candidate["box"]))
    except (OSError, SubprocessError):
        return None, None
    line = candidate if crop_value("invoice_number", output["text"]) == candidate["value"] else None
    word = confirmation_from_tokens(output["tokens"], candidate, bounds, raster.size)
    return line, word
