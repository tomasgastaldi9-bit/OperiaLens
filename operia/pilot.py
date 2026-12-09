"""Build and audit the family-disjoint pilot and export labeled candidates."""
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

from operia.dataset import FIELDS, SIZE, generate, write_json
from operia.extraction import extract, normalize, spatial_lines
from operia.ocr import recognize

ROOT = Path("data/pilot")
PROFILES = ("clean", "shadow_noise", "rotation", "perspective", "jpeg_low_resolution")
SPLITS = {"train": list(range(18)), "validation": list(range(18, 24)), "test": list(range(24, 30))}


def overlap(candidate, evidence):
    if candidate is None:
        return False
    x0, y0, x1, y1 = candidate
    a, b, c, d = evidence
    intersection = max(0, min(x1, c)-max(x0, a)) * max(0, min(y1, d)-max(y0, b))
    union = (x1-x0)*(y1-y0) + (c-a)*(d-b) - intersection
    return intersection / max(1, union) >= .35


def positive(candidate, evidence):
    return any(candidate["field"] == ref["field"] and candidate["value"] == ref["value"]
               and overlap(candidate["box"], ref["box"]) for ref in evidence)


def proposals(tokens):
    for line in spatial_lines(tokens):
        for left in range(len(line)):
            for right in range(left + 1, min(left + 6, len(line) + 1)):
                span = line[left:right]
                text = " ".join(t["text"] for t in span)
                boxes = [t["box"] for t in span]
                box = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                       max(b[2] for b in boxes), max(b[3] for b in boxes)]
                for field in FIELDS:
                    value = normalize(field, text)
                    if value is not None:
                        yield dict(field=field, value=value, raw=text, box=box,
                                   confidence=sum(t["confidence"] for t in span)/len(span))


def evaluate(record):
    ocr = recognize(ROOT / record["file"])
    extracted = extract(ocr["text"], ocr["tokens"])
    raw = list(proposals(ocr["tokens"]))
    filtered = [c for c in extracted["candidates"] if c.get("field") and c["rejection"] in (None, "ambiguous_values")]
    for candidate in raw:
        candidate["positive"] = positive(candidate, record["evidence"])
        candidate["retained"] = any(candidate["field"] == c["field"] and candidate["value"] == c["value"]
                                    and overlap(candidate["box"], c["box"]) for c in filtered if c["box"])
    counts = Counter()
    for field, value in record["values"].items():
        if value is None:
            counts["unscored_missing_or_ambiguous"] += 1
            if extracted["values"][field] is not None:
                counts["false_values_on_null_fields"] += 1
            continue
        counts["expected"] += 1
        evidence = [e for e in record["evidence"] if e["field"] == field and e["value"] == value]
        if not evidence or any(not (0 <= e["box"][0] < e["box"][2] <= SIZE[0] and 0 <= e["box"][1] < e["box"][3] <= SIZE[1]) for e in evidence):
            counts["generation_error"] += 1
            continue
        found = [c for c in raw if c["field"] == field and c["positive"]]
        counts["before_filters"] += bool(found)
        kept = any(c["retained"] for c in found)
        counts["after_filters"] += kept
        if not found:
            ref_found = any(positive(c, evidence) for c in proposals(record["tokens"]) if c["field"] == field)
            counts["ocr_error" if ref_found else "proposal_error"] += 1
        elif not kept:
            counts["filtering_error"] += 1
        elif extracted["values"][field] != value:
            counts["selection_error"] += 1
        else:
            counts["selected_correct"] += 1
    return dict(id=record["id"], split=record["split"], family=record["family"], stats=dict(counts),
                candidates=raw, extraction=extracted, ocr=ocr)


def audit(records):
    canvas = Image.new("RGB", (1140, 8*195), "white")
    featured = [(family, PROFILES[n % len(PROFILES)]) for n, family in enumerate(SPLITS["train"] + SPLITS["validation"])]
    draw = ImageDraw.Draw(canvas)
    for n, (family, profile) in enumerate(featured):
        record = next(r for r in records if r["family"] == family and r["profile"] == profile)
        with Image.open(ROOT / record["file"]) as source:
            tile = source.convert("RGB")
        overlay = ImageDraw.Draw(tile)
        for e in record["evidence"]:
            overlay.rectangle(e["box"], outline="#dc2626", width=3)
        x, y = n % 3 * 380, n // 3 * 195
        canvas.paste(tile.resize((255, 171)), (x, y + 18))
        draw.text((x+2, y+2), f'Family {family} {record["split"]} {profile}', fill="black")
    canvas.save("reports/pilot_audit.png")


def run():
    specs = [(i, SPLITS["train"][i % 18], "train") for i in range(80)]
    specs += [(i+80, SPLITS["validation"][i % 6], "validation") for i in range(20)]
    records = generate(ROOT, specs, PROFILES, pilot=True)
    groups = defaultdict(set)
    hashes = defaultdict(set)
    for r in records:
        assert r["family"] in SPLITS[r["split"]]
        groups[r["original"]].add(r["split"])
        hashes[r["sha256"]].add(r["split"])
    assert len(records) == 500 and len(groups) == 100
    assert all(len(s) == 1 for s in groups.values())
    assert all(len(s) == 1 for s in hashes.values())
    assert len(set().union(*map(set, SPLITS.values()))) == 30
    write_json(Path("reports/families.json"), {
        "splits": SPLITS, "pilot_originals": {"train": 80, "validation": 20, "test": 0},
        "final_target": {"originals": 1000, "images": 5000},
        "families": [{"id": f, "layout_seed": f, "alternate_labels": bool(f % 2),
                      "font_design": f % 3, "label_origin": 42 + f % 5 * 5,
                      "value_alignment": f % 3, "offset_column": f % 4 == 1}
                     for f in range(30)],
    })
    totals = defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(evaluate, records))
    for result, record in zip(results, records):
        for key in ("overall", record["split"], f'{record["split"]}/{record["profile"]}'):
            totals[key].update(result["stats"])
    summary = {k: {**v, **{f"recall_{stage}": v[stage]/v["expected"]
                          for stage in ("before_filters", "after_filters")}}
               for k, v in totals.items()}
    write_json(Path("reports/pilot.json"), summary)
    for name, content in (("pilot_candidates", results), ("pilot_manifest", records)):
        Path(f"reports/{name}.json.gz").write_bytes(gzip.compress(json.dumps(content, ensure_ascii=False).encode(), mtime=0))
    audit(records)
    return summary["overall"]


if __name__ == "__main__":
    print(run())
