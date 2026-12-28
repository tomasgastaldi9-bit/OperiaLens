from subprocess import TimeoutExpired
from time import perf_counter

from PIL import Image

from operia import number_header_review as review


def test_review_skips_ocr_when_budget_is_exhausted(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("OCR must not run after the deadline")

    monkeypatch.setattr(review, "recognize", unexpected)
    assert review.header_review_suggestion(None, extraction_started=perf_counter()-23) is None
    assert review.header_review_suggestion(None, extraction_started=perf_counter(),
                                           recovery_deadline=perf_counter()-1) is None


def test_review_abstains_after_ocr_timeout(monkeypatch):
    def expired(*args, **kwargs):
        raise TimeoutExpired("tesseract", 5)

    monkeypatch.setattr(review, "recognize", expired)
    assert review.header_review_suggestion(Image.new("L", (760, 510)), extraction_started=perf_counter()) is None


def test_header_candidate_at_the_border_never_runs_confirmation(monkeypatch):
    monkeypatch.setattr(review, "recognize", lambda *args, **kwargs: {"tokens": []})
    monkeypatch.setattr(review, "number_label_reason", lambda *args: review.LABEL_FOUND)
    monkeypatch.setattr(review, "locate_header_number",
                        lambda *args, **kwargs: {"value": "INV-012", "box": [650, 70, 755, 85]})

    def unexpected(*args, **kwargs):
        raise AssertionError("A candidate at the border must be rejected")

    monkeypatch.setattr(review, "compare_confirmation", unexpected)
    assert review.header_review_suggestion(Image.new("L", (760, 510)), extraction_started=perf_counter()) is None
