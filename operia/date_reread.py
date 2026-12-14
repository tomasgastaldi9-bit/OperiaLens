"""Verify an experimental issue-date suggestion with localized OCR."""
from math import ceil, floor
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from operia.dataset import SIZE
from operia.header_policy_experiment import normalize_issue_value
from operia.ocr import recognize


def date_crop(raster, box):
    if box is None:
        return None
    width, height = raster.size
    left, top, right, bottom = (coordinate * pixels / canonical
                                for coordinate, pixels, canonical in zip(
                                    box, (width, height)*2, SIZE*2, strict=True))
    if right <= left or bottom <= top:
        return None
    pad = max(1, (bottom - top) * .15)
    bounds = (max(0, floor(left-pad)), max(0, floor(top-pad)),
              min(width, ceil(right+pad)), min(height, ceil(bottom+pad)))
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        return None
    crop = raster.crop(bounds).convert("L")
    return ImageOps.expand(crop.resize((crop.width*3, crop.height*3), Image.Resampling.LANCZOS),
                           border=12, fill=255)


def read_date_crop(crop):
    with TemporaryDirectory() as temp:
        path = Path(temp) / "date.png"
        crop.save(path)
        return recognize(path, psm=7, dpi=300)["text"]


def confirmed_date(baseline, suggestion, raster, *, read=read_date_crop):
    """Retain serving outputs and require agreement for new suggestions."""
    if baseline[0] is not None or suggestion[0] is None:
        return baseline, None
    crop = date_crop(raster, suggestion[1])
    if crop is None:
        return baseline, None
    try:
        second = normalize_issue_value(read(crop).strip())
    except (OSError, SubprocessError):
        return baseline, None
    return (suggestion if second == suggestion[0] else baseline), second
