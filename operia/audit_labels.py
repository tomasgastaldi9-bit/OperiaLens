"""Verify supervision exports and produce an evidence overlay for review."""
import gzip
import json
from collections import Counter, defaultdict

from PIL import Image, ImageDraw

from operia.audit_ocr import REPORT, load_frozen
from operia.dataset import write_json
from operia.pilot import overlap
from operia.session41 import V2, frozen_inputs


def verified_labels(pages, manifest):
    metrics = defaultdict(Counter)
    records = {r["id"]: r for r in manifest}
    assert len(pages) == len(records) == 500
    assert {p["id"] for p in pages} == set(records)
    for page in pages:
        record = records[page["id"]]
        assert page["split"] == record["split"] and page["family"] == record["family"]
        totals = metrics[page["split"]]
        positives = Counter()
        for candidate in page["candidates"]:
            field, value, box = (candidate[k] for k in ("field", "value", "box"))
            positive = any(e["field"] == field and e["value"] == value and overlap(box, e["box"])
                           for e in record["evidence"])
            assert candidate["positive"] == positive
            assert candidate["supervised_label"] == (None if record["values"][field] is None else int(positive))
            assert not ({"positive", "supervised_label", "truth"} & candidate["features"].keys())
            totals["candidates"] += 1
            totals["unlabeled"] += candidate["supervised_label"] is None
            totals["positives"] += positive
            totals["rule_rejected_positives"] += positive and candidate["rule_rejection"] is not None
            positives[field] += positive
        totals["fields_with_multiple_positives"] += sum(n > 1 for n in positives.values())
    return metrics


def overlay(pages, manifest):
    output = Image.new("RGB", (1140, 840), "white")
    canvas = ImageDraw.Draw(output)
    by_id = {p["id"]: p for p in pages}
    subset = ["000_clean", "002_clean", "005_clean", "080_rotation", "082_shadow_noise", "088_perspective",
              "011_clean", "083_rotation", "087_jpeg_low_resolution"]
    records = {r["id"]: r for r in manifest}
    for i, key in enumerate(subset):
        record = records[key]
        with Image.open(V2 / record["file"]) as image:
            tile = image.convert("RGB")
        draw = ImageDraw.Draw(tile)
        for item in record["evidence"]:
            draw.rectangle(item["box"], outline="#dc2626", width=2)
        for item in by_id[key]["candidates"]:
            if item["positive"]:
                draw.rectangle(item["box"], outline="#b45309" if item["rule_rejection"] else "#15803d", width=1)
        x, y = i % 3 * 380, i // 3 * 280
        canvas.text((x+3, y+1), key + " " + record["split"], fill="black")
        output.paste(tile.resize((377, 253)), (x, y+20))
    output.save(REPORT / "label_overlay.png")


def run():
    def load(name):
        return json.loads(gzip.decompress((REPORT / f"{name}.json.gz").read_bytes()))

    frozen = frozen_inputs()
    v2 = load_frozen(V2, gzip.decompress((REPORT / "v2_manifest.json.gz").read_bytes()))
    pages = load("pilot_v2_pages")
    write_json(REPORT / "label_audit.json", {
        "frozen_v1": verified_labels(load("frozen_v1_pages"), frozen),
        "pilot_v2": verified_labels(pages, v2),
    })
    overlay(pages, v2)


if __name__ == "__main__":
    run()
