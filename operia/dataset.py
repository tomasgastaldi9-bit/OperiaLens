"""Generate invoices and independent annotations from deterministic records."""
import hashlib
import json
import random
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FIELDS = ("supplier", "invoice_number", "date", "currency", "subtotal", "tax", "total")
LABELS = dict(zip(FIELDS, ("Supplier", "Invoice Number", "Invoice Date", "Currency", "Subtotal", "Sales Tax", "Amount Due")))
ALTERNATIVE = dict(zip(FIELDS, ("Vendor", "Invoice ID", "Billing Date", "Currency Code", "Net Amount", "VAT Amount", "Grand Total")))
SIZE = (760, 510)
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def render(index, family, pilot=False):
    rng = random.Random(index + (41000 if pilot else 100))
    base = Decimal(rng.randrange(1100, 250000)) / 100
    tax = (base * Decimal("0.08")).quantize(Decimal("0.01"))
    values = dict(zip(FIELDS, (
        rng.choice(("Alder", "Birch", "Cedar", "Maple")) + " Office Supply",
        f"{'P' if pilot else 'B'}-{index + 1000}",
        (date(2025, 1, 1) + timedelta(days=index)).isoformat(),
        ("USD", "EUR")[index % 2], f"{base:.2f}", f"{tax:.2f}", f"{base + tax:.2f}",
    )))
    labels = ALTERNATIVE if pilot and family % 2 else LABELS
    image = Image.new("L", SIZE, 255)
    draw = ImageDraw.Draw(image)
    face = ("DejaVuSans.ttf", "DejaVuSerif.ttf", "DejaVuSansMono.ttf")[family % 3]
    font = ImageFont.truetype(str(FONT_DIR / face), 19 + (family // 3) % 3)
    tokens, evidence, lines = [], [], []

    def put(text, x, y, line):
        box = list(draw.textbbox((x, y), text, font=font))
        draw.text((x, y), text, font=font, fill=25)
        offset = 0
        for word in text.split():
            start = text.index(word, offset)
            left = x + draw.textlength(text[:start], font=font)
            tokens.append(dict(text=word, box=[round(left), box[1], round(left + draw.textlength(word, font=font)), box[3]], confidence=100, line=line))
            offset = start + len(word)
        return box

    put("INVOICE", 42 + family % 5 * 5, 24, 0)
    lines.append("INVOICE")
    order = list(FIELDS)
    if pilot:
        random.Random(family).shuffle(order)
    for row, field in enumerate(order):
        if pilot and index % 13 == 0 and field == "tax":
            values[field] = None
            continue
        x = 42 + family % 5 * 5
        y = 78 + row * 45
        value = values[field]
        shown = value.replace(".", ",") if pilot and family % 4 == 0 and field in FIELDS[4:] else value
        label = labels[field] + ":"
        vx = max(x + round(draw.textlength(label + "  ", font=font)), 340) if family % 3 else x + round(draw.textlength(label + "  ", font=font))
        if pilot and family % 4 == 1:
            vx += 60
        put(label, x, y, row + 1)
        box = put(shown, vx, y, row + 1)
        evidence.append(dict(field=field, value=value, box=box))
        lines.append(label + " " + shown)
        if pilot and field == "total" and index % 11 == 0:
            other = f"{base + tax + 1:.2f}"
            put(other, 595, y, row + 1)
            lines[-1] += " " + other
            values[field] = None
            evidence.pop()
    if pilot and index % 5 == 0 and values["total"] is not None:
        put("Payment Copy:", 42, 420, 9)
        box = put(values["total"], 350, 420, 9)
        evidence.append(dict(field="total", value=values["total"], box=box))
        lines.append("Payment Copy: " + values["total"])
    return np.array(image), values, tokens, evidence, "\n".join(lines)


def degrade(image, profile, seed):
    matrix = np.eye(3)
    height, width = image.shape
    if profile == "blur":
        image = cv2.GaussianBlur(image, (11, 11), 2.5)
    elif profile == "low_contrast":
        image = np.rint(image * .31 + 120).astype("uint8")
    elif profile == "shadow_noise":
        gradient = np.exp(-((np.arange(width) - width * .3) / (width * .25)) ** 2)
        image = np.clip(image - 105 * gradient + np.random.default_rng(seed).normal(0, 8, image.shape), 0, 255).astype("uint8")
    elif profile == "rotation":
        matrix[:2] = cv2.getRotationMatrix2D((width / 2, height / 2), 3 + seed % 3, 1)
    elif profile == "perspective":
        src = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        matrix = cv2.getPerspectiveTransform(src, np.float32([[18, 24], [width-31, 5], [width-8, height-17], [25, height-9]]))
    elif profile == "jpeg_low_resolution":
        image = cv2.GaussianBlur(image, (5, 5), .9)
        small = cv2.resize(image, (width//2, height//2), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 27])
        if not ok:
            raise ValueError("JPEG encoding failed")
        image = cv2.resize(cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE), (width, height))
    if profile in {"rotation", "perspective"}:
        image = cv2.warpPerspective(image, matrix, (width, height), borderValue=255)
    return image, matrix


def transform(items, matrix):
    result = []
    for item in items:
        x0, y0, x1, y1 = item["box"]
        corners = np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]])
        points = cv2.perspectiveTransform(corners, matrix)[0]
        result.append({**item, "box": [*np.floor(points.min(0)).astype(int).tolist(), *np.ceil(points.max(0)).astype(int).tolist()]})
    return result


def generate(root, specs, profiles, pilot=False, *, renderer=render, degradation=degrade):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for index, family, split in specs:
        original, values, tokens, evidence, reference = renderer(index, family, pilot)
        for profile in profiles:
            pixels, matrix = degradation(original, profile, index)
            path = root / f"{index:03d}_{profile}.png"
            if not cv2.imwrite(str(path), pixels):
                raise OSError(path)
            records.append(dict(id=path.stem, original=index, family=family, split=split,
                                profile=profile, file=path.name, sha256=digest(path),
                                values=values, tokens=transform(tokens, matrix),
                                evidence=transform(evidence, matrix), reference=reference,
                                contrast=int(np.ptp(pixels)), std=float(pixels.std()),
                                laplacian_variance=float(cv2.Laplacian(pixels, cv2.CV_64F).var())))
    write_json(root / "manifest.json", records)
    return records


if __name__ == "__main__":
    generate("data/baseline", [(i, i % 3, "baseline") for i in range(12)], ("clean", "blur", "low_contrast"))
