from runtimes.rapid.ocr_runner import words


def test_rapid_word_boxes_keep_identifier_punctuation_and_leading_zeroes():
    line = "No. 0007-A"
    boxes = [[[i, 0], [i+1, 0], [i+1, 2], [i, 2]] for i, _ in enumerate(line)]
    result = words(line, boxes, list(line), [0.75] * len(line))
    assert result[1] == {"text": "0007-A", "box": [4, 0, 10, 2], "confidence": 75}


def test_rapid_word_boxes_abstain_when_character_alignment_differs():
    assert words("INV-001", [[[0, 0]]] * 7, list("INV-007"), [1] * 7) == []
