"""Version-two layouts and a bounded sensor-noise shadow simulation."""
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from operia.dataset import FONT_DIR, SIZE, degrade, render

STYLES = ("stacked", "right_aligned", "two_panels", "summary_footer", "vertical_cards", "ledger")


def render_v2(index, family, pilot=True):
    _, values, source_tokens, source_evidence, _ = render(index, family, pilot)
    image = Image.new("L", SIZE, 255)
    draw = ImageDraw.Draw(image)
    style, variant = family % len(STYLES), family // len(STYLES)
    face = ("DejaVuSans.ttf", "DejaVuSerif.ttf", "DejaVuSansMono.ttf")[family % 3]
    font = ImageFont.truetype(str(FONT_DIR / face), 15 if style == 2 else 17 + family % 3)
    source_by_row = {}
    for token in source_tokens:
        source_by_row.setdefault(token["line"], []).append(token)
    source_rows = list(source_by_row.values())[1:]
    rng = random.Random(2300 + family)
    sequence = list(range(len(source_rows)))
    rng.shuffle(sequence)
    tokens, evidence = [], []

    def put(words, x, y, row_id):
        boxes = []
        for word in words:
            box = list(draw.textbbox((int(x), y), word, font=font))
            draw.text((int(x), y), word, font=font, fill=22)
            tokens.append(dict(text=word, box=box, confidence=100, line=row_id))
            boxes.append(box)
            x += draw.textlength(word + " ", font=font)
        return [boxes[0][0], min(b[1] for b in boxes), boxes[-1][2], max(b[3] for b in boxes)]

    put(["INVOICE"], 36 + 8 * variant, 21, 0)
    rendered = [(21, 36 + 8 * variant, "INVOICE")]
    for slot, source_id in enumerate(sequence):
        source = source_rows[source_id]
        words = [t["text"] for t in source]
        label_len = next(i for i, word in enumerate(words, 1) if word.endswith(":"))
        label, parts = words[:label_len], words[label_len:]
        vertical = style in (0, 4)
        if style in (0, 2, 4):
            column, row = ((slot % 2, slot // 2) if variant % 2 else (slot // 4, slot % 4))
            x, y = 28 + column*352 + variant*5, 70 + row*(92 if vertical else 69)
            vx = x if vertical else max(x + 148, x + int(draw.textlength(" ".join(label), font=font)) + 12)
            if style == 4:
                draw.rectangle((x-7, y-6, x+312, y+55), outline=197, width=1)
        else:
            x = 35 + variant*9
            y = 74 + slot*(34 if style == 3 else 49)
            if style == 3 and slot >= 4:
                x += 180
                y += 77
            vx = (405 if style == 1 else x + 245)
            if style == 5:
                draw.line((x, y+24, 718, y+24), fill=175, width=1)
        vy = y + 26 if vertical else y
        row_id = 2*slot+1
        put(label, x, y, row_id)
        if " ".join(label) in ("Amount Due:", "Grand Total:") and values["total"] is None:
            put(parts[:1], vx, vy, row_id+int(vertical))
            put(parts[1:], vx+88, vy, row_id+int(vertical))
        else:
            value_box = put(parts, vx, vy, row_id+int(vertical))
            for ref in source_evidence:
                if ref["box"][1] == source[label_len]["box"][1]:
                    evidence.append({**ref, "box": value_box})
        if vertical:
            rendered.extend([(y, x, " ".join(label)), (vy, vx, " ".join(parts))])
        else:
            rendered.append((y, x, " ".join(words)))
    lines = [line for _, _, line in sorted(rendered)]
    return np.array(image), values, tokens, evidence, "\n".join(lines)


def degrade_v2(image, profile, seed):
    if profile != "shadow_noise":
        return degrade(image, profile, seed)
    height, width = image.shape
    rng = np.random.default_rng(4100 + seed)
    x = np.arange(width)[None, :]
    y = np.arange(height)[:, None]
    axis = x - (.27 * width + .23 * y)
    illumination = 1 - .45 * np.exp(-(axis / (.25 * width)) ** 2)
    noisy = image * illumination + rng.normal(0, 4.5, image.shape)
    return np.rint(noisy).clip(0, 255).astype(np.uint8), np.eye(3)
