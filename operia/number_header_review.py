"""Time-bounded invoice-number suggestions for the opt-in review worker."""
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from time import perf_counter

from operia.dataset import SIZE
from operia.number_column_locator import locate_aligned_column_number, locate_column_number
from operia.number_header_reread import expanded_header, locate_header_number, project_header_tokens
from operia.number_label_review import LABEL_FOUND, number_label_reason
from operia.number_role_evidence import competing_number_evidence, number_role_conflict
from operia.number_word_confirmation import compare_confirmation
from operia.ocr import recognize

RIGHT_MARGIN = 10
MAX_EXTRA_SECONDS = 5
EXTRACTION_CUTOFF = 22


def header_review_suggestion(raster, *, extraction_started, number_role_guard=True, number_reference_guard=True):
    deadline = min(perf_counter() + MAX_EXTRA_SECONDS, extraction_started + EXTRACTION_CUTOFF)
    if perf_counter() >= deadline:
        return None
    try:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "number.png"

            def read(image, psm):
                image.save(path)
                return recognize(path, psm=psm, dpi=300, timeout=max(0, deadline - perf_counter()))

            header = read(expanded_header(raster), 6)
            tokens = project_header_tokens(header["tokens"], raster)
            if number_label_reason(tokens, raster) != LABEL_FOUND:
                return None
            candidate = (locate_header_number(raster, read_header=lambda _: tokens)
                         or locate_column_number(tokens) or locate_aligned_column_number(tokens))
            if candidate is None or SIZE[0] - candidate["box"][2] <= RIGHT_MARGIN:
                return None
            if number_role_guard and number_role_conflict(
                candidate["value"], candidate["box"],
                competing_number_evidence(tokens, include_reference=number_reference_guard)
            ):
                return None
            _, word = compare_confirmation(raster, candidate, read=lambda crop: read(crop, 7))
            if word and perf_counter() < deadline and SIZE[0] - word["box"][2] > RIGHT_MARGIN:
                return word
    except (OSError, SubprocessError):
        return None
    return None
