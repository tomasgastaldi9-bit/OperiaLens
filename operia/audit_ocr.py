"""Bounded OCR ablations and order-aware error measures for session 4.1."""
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np

from operia.dataset import digest, transform, write_json
from operia.ocr import distance, recognize

REPORT = Path("reports/session41")
PROFILES = ("clean", "shadow_noise", "rotation", "perspective", "jpeg_low_resolution")


@dataclass(frozen=True)
class Configuration:
    psm: int = 3
    dpi: int = 300
    scale: int = 1
    method: str = "original"
    deskew: bool = False


GRID = (
    Configuration(), Configuration(psm=6), Configuration(psm=11),
    Configuration(psm=6, dpi=150), Configuration(psm=6, scale=2),
    Configuration(psm=6, method="otsu"), Configuration(psm=6, method="flatten"),
    Configuration(psm=6, method="flatten", deskew=True),
    Configuration(psm=11, method="flatten", deskew=True),
)


def load_frozen(root, published):
    rows = json.loads(published)
    for row in rows:
        if digest(root / row["file"]) != row["sha256"]:
            raise ValueError(f"Frozen image hash mismatch: {row['id']}")
    return rows


def flatten(gray):
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    background = cv2.GaussianBlur(background, (0, 0), 5)
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    return cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]


def rotation(gray):
    return ink_rotation(255 - flatten(gray))


def ink_rotation(ink):
    height, width = ink.shape
    if not np.any(ink):
        return 0.0, np.eye(3)
    scores = []
    for angle in range(-7, 8):
        matrix = cv2.getRotationMatrix2D((width/2, height/2), angle, 1)
        rotated = cv2.warpAffine(ink, matrix, (width, height))
        projection = rotated.sum(axis=1).astype(float)
        scores.append((np.square(np.diff(projection)).sum(), -abs(angle), angle, matrix))
    score, _, angle, matrix = max(scores, key=lambda item: item[:3])
    if score < 1.08 * scores[7][0]:
        return 0.0, np.eye(3)
    return angle, np.vstack((matrix, [0, 0, 1]))


def rows(tokens):
    """Cluster by center distance relative to typical and individual glyph height."""
    if not tokens:
        return []
    height = lambda t: max(1, t["box"][3] - t["box"][1])
    center = lambda t: (t["box"][1] + t["box"][3]) / 2
    typical = median(map(height, tokens))
    result = []
    for token in sorted(tokens, key=center):
        if not result or center(token) - median(map(center, result[-1])) > .60 * min(typical, height(token)):
            result.append([])
        result[-1].append(token)
    return [sorted(group, key=lambda t: t["box"][0]) for group in result]


def read(path, config, *, recognize_page=recognize):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(path)
    flattened = flatten(gray) if config.deskew and config.method == "flatten" else None
    if flattened is not None:
        angle, matrix = ink_rotation(255 - flattened)
    else:
        angle, matrix = rotation(gray) if config.deskew else (0., np.eye(3))
    if angle:
        gray = cv2.warpPerspective(gray, matrix, gray.shape[::-1], borderValue=255)
    if config.method == "flatten":
        gray = flattened if flattened is not None and not angle else flatten(gray)
    if config.method == "otsu":
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    if config.scale != 1:
        gray = cv2.resize(gray, None, fx=config.scale, fy=config.scale, interpolation=cv2.INTER_CUBIC)
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "page.png"
        cv2.imwrite(str(prepared), gray)
        output = recognize_page(prepared, psm=config.psm, dpi=config.dpi)
    normalized = []
    for token in output["tokens"]:
        box = [value / config.scale for value in token["box"]]
        normalized.append({**token, "box": box})
    for token, original in zip(normalized, transform(normalized, np.linalg.inv(matrix))):
        token["image_box"] = original["box"]
    return {**output, "tokens": normalized, "angle": angle, "matrix": matrix.tolist()}


def metrics(reference, prediction):
    ref, pred = " ".join(reference.split()), " ".join(prediction.split())
    rw, pw = ref.split(), pred.split()
    matched = sum((Counter(rw) & Counter(pw)).values())
    return dict(char_edits=distance(ref, pred), chars=len(ref),
                word_edits=distance(rw, pw), words=len(rw),
                bag_word_errors=max(len(rw), len(pw)) - matched)


def aggregate(items):
    return {f"{name}_{mode}": (
        sum(item[num] for item in items) / max(1, sum(item[den] for item in items)) if mode == "micro"
        else mean(item[num] / max(1, item[den]) for item in items))
        for name, num, den in (("cer", "char_edits", "chars"),
                               ("wer", "word_edits", "words"),
                               ("bag_wer_lower_bound", "bag_word_errors", "words"))
        for mode in ("micro", "macro")}


def measure(record, output):
    spatial = " ".join(t["text"] for group in rows(output["tokens"]) for t in group)
    return {
        "native": metrics(record["reference"], output["text"]),
        "row_order": metrics(record["reference"], spatial),
    }


def tune(frozen, root):
    # Nine fixed training originals, all five profiles.
    originals = {0, 1, 2, 3, 4, 5, 6, 7, 8}
    sample = [r for r in frozen if r["split"] == "train" and r["original"] in originals]
    assert len(sample) == len(originals) * len(PROFILES)
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for config in GRID:
            outputs = list(pool.map(lambda r: read(root / r["file"], config), sample))
            pages = [dict(id=r["id"], profile=r["profile"], angle=o["angle"], **measure(r, o))
                     for r, o in zip(sample, outputs)]
            summary = {order: aggregate([p[order] for p in pages]) for order in ("native", "row_order")}
            by_profile = {profile: aggregate([p["row_order"] for p in pages if p["profile"] == profile])
                          for profile in PROFILES}
            results.append(dict(config=asdict(config), metrics=summary, by_profile=by_profile, pages=pages))
    winner = min(results, key=lambda r: r["metrics"]["row_order"]["wer_micro"])
    write_json(REPORT / "training_grid.json", dict(selection="minimum row-order micro WER, ties in grid order",
                                                 split="train", winner=winner["config"], runs=results))
    return winner["config"]
