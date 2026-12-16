"""Read one header with the CPU-only RapidOCR runtime."""
import argparse
import json
import re
from pathlib import Path


def words(line, boxes, chars, confidences):
    # RapidOCR 1.4 returns a polygon per character, including whitespace.
    # If the alignments disagree, avoid attaching a word to unrelated evidence.
    if "".join(chars) != line or not len(line) == len(boxes) == len(confidences):
        return []
    result = []
    for match in re.finditer(r"\S+", line):
        start, end = match.span()
        points = [point for box in boxes[start:end] for point in box]
        xs, ys = zip(*points)
        result.append(dict(text=match[0], box=[int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                           confidence=100 * min(float(s) for s in confidences[start:end])))
    return result


def main():
    from contextlib import redirect_stdout
    import sys

    import cv2
    from rapidocr_onnxruntime import RapidOCR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("max_side", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with redirect_stdout(sys.stderr):
        engine = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, det_limit_side_len=args.max_side,
                          det_limit_type="max", max_side_len=args.max_side)
        rows, _ = engine(str(args.image), use_cls=False, return_word_box=True)
    tokens = [dict(word, line=index)
              for index, (_, text, _, boxes, chars, confidences) in enumerate(rows or [])
              for word in words(text, boxes, chars, confidences)]
    print(json.dumps(tokens, allow_nan=False))


if __name__ == "__main__":
    main()
