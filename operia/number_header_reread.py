"""Recover invoice numbers from an enlarged header and corroborate their crop."""
from math import ceil
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory

from PIL import Image

from operia.header_policy_experiment import supplemental_headers
from operia.invoice_io import canonical
from operia.ml_v4_candidates import crop_value, read_crop
from operia.date_reread import date_crop
from operia.ocr import recognize

HEADER_FRACTION = .42
SCALE = 3
EMPTY = {"invoice_number": (None, None), "date": (None, None)}


def expanded_header(raster):
    width, height = raster.size
    bottom = ceil(height * HEADER_FRACTION)
    crop = raster.crop((0, 0, width, bottom)).convert("L")
    return crop.resize((width*SCALE, bottom*SCALE), Image.Resampling.LANCZOS)


def project_header_tokens(tokens, raster):
    width, height = raster.size
    return canonical(tokens, width*SCALE, height*SCALE)


def header_tokens(raster):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "header.png"
        expanded_header(raster).save(path)
        result = recognize(path, psm=6, dpi=300)
    return project_header_tokens(result["tokens"], raster)


def locate_header_number(raster, *, read_header=header_tokens):
    value, box = supplemental_headers(read_header(raster), EMPTY)["invoice_number"]
    if value is None or box is None:
        return None
    return {"value": value, "box": box}


def confirm_header_number(raster, candidate, *, read_value=read_crop):
    if candidate is None:
        return None, "no_header_candidate"
    try:
        crop = date_crop(raster, candidate["box"])
        if crop is None:
            return None, "invalid_crop"
        second = crop_value("invoice_number", read_value(crop)["text"])
    except (OSError, SubprocessError):
        return None, "ocr_failed"
    if second != candidate["value"]:
        return None, "unconfirmed_header_read"
    return candidate, "confirmed"


def read_header_number(raster, *, read_header=header_tokens, read_value=read_crop):
    try:
        candidate = locate_header_number(raster, read_header=read_header)
    except (OSError, SubprocessError):
        return None, "ocr_failed"
    return confirm_header_number(raster, candidate, read_value=read_value)
