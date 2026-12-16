from runtimes.rapid.ocr_runner import words
from operia import number_light_ocr_benchmark as benchmark


def test_rapid_word_boxes_keep_identifier_punctuation_and_leading_zeroes():
    line = "No. 0007-A"
    boxes = [[[i, 0], [i+1, 0], [i+1, 2], [i, 2]] for i, _ in enumerate(line)]
    result = words(line, boxes, list(line), [0.75] * len(line))
    assert result[1] == {"text": "0007-A", "box": [4, 0, 10, 2], "confidence": 75}


def test_rapid_word_boxes_abstain_when_character_alignment_differs():
    assert words("INV-001", [[[0, 0]]] * 7, list("INV-007"), [1] * 7) == []


def test_row_fallback_never_replaces_an_existing_candidate(tmp_path, monkeypatch):
    candidate = {"value": "INV-012", "box": [20, 20, 50, 31]}
    monkeypatch.setattr(benchmark, "read_header", lambda *args: ("ok", 15, []))
    monkeypatch.setattr(benchmark, "project_header_tokens", lambda *args: [])
    monkeypatch.setattr(benchmark, "locate_header_number", lambda *args, **kwargs: candidate)
    monkeypatch.setattr(benchmark, "compare_confirmation", lambda *args, **kwargs: (None, candidate))

    def unexpected(_):
        raise AssertionError("An existing candidate must keep precedence")

    result = benchmark.recognize_capture(None, tmp_path / "header.png", 0, "tesseract-6", None,
                                         eligible=True, fallback=unexpected)
    assert result["confirmed"] == candidate
    assert not result["added_candidate"]
