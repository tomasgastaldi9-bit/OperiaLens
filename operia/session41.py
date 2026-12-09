"""Replay the historical pilot on frozen PNGs and evaluate version two."""
import gzip
import json
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from operia.audit_candidates import audit
from operia.audit_dataset import STYLES, degrade_v2, render_v2
from operia.audit_ocr import Configuration, REPORT, aggregate, load_frozen, measure, read, tune
from operia.dataset import generate, write_json
from operia.pilot import PROFILES, SPLITS

BASELINE = "354eaa0d32aa89e5e0ed0bb775594ba20841aa6a"
FROZEN = Path("data/pilot")
V2 = Path("data/pilot_v2")


def historical(file):
    return subprocess.check_output(["git", "show", f"{BASELINE}:reports/{file}"])


def frozen_inputs():
    pilot_manifest = gzip.decompress(historical("pilot_manifest.json.gz"))
    baseline_manifest = historical("baseline_manifest.json")
    for root, manifest in ((FROZEN, pilot_manifest), (Path("data/baseline"), baseline_manifest)):
        if not root.exists():
            rows = json.loads(manifest)
            specs = [(r["original"], r["family"], r["split"]) for r in rows if r["profile"] == "clean"]
            profiles = tuple(dict.fromkeys(r["profile"] for r in rows))
            generate(root, specs, profiles, pilot=root == FROZEN)
        load_frozen(root, manifest)
    return json.loads(pilot_manifest)


def compressed(path, content):
    path.write_bytes(gzip.compress(json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0))


def validate(rows):
    families, originals, hashes, profiles = (defaultdict(set) for _ in range(4))
    for row in rows:
        assert row["family"] in SPLITS[row["split"]] and row["split"] != "test"
        families[row["family"]].add(row["split"])
        originals[row["original"]].add(row["split"])
        hashes[row["sha256"]].add(row["split"])
        profiles[row["original"]].add(row["profile"])
        assert {e["field"] for e in row["evidence"]} == {k for k, v in row["values"].items() if v is not None}
    assert len(rows) == 500 and len(originals) == 100 and len(families) == 24
    assert all(len(s) == 1 for d in (families, originals, hashes) for s in d.values())
    assert all(s == set(PROFILES) for s in profiles.values())
    assert Counter(r["split"] for r in rows) == {"train": 400, "validation": 100}


def evaluate(root, records, config, key):
    def process(record):
        result = read(root / record["file"], config)
        candidates, counts, diagnostics = audit(record, result["tokens"])
        return dict(id=record["id"], family=record["family"], split=record["split"],
                    profile=record["profile"], angle=result["angle"], scores=measure(record, result),
                    counts=counts, diagnostics=diagnostics, candidates=candidates, ocr=result)

    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(process, records))
    groups = defaultdict(list)
    for page in pages:
        groups["overall"].append(page)
        groups[page["split"]].append(page)
        groups[f'{page["split"]}/{page["profile"]}'].append(page)
    output = {}
    for name, group in groups.items():
        counts = Counter()
        for page in group:
            counts.update(page["counts"])
        denominator = counts["expected"]
        output[name] = dict(pages=len(group), counts=dict(counts),
                            before=counts["before_filters"]/denominator,
                            after=counts["after_filters"]/denominator,
                            ocr={order: aggregate([p["scores"][order] for p in group]) for order in ("native", "row_order")})
    compressed(REPORT / f"{key}_pages.json.gz", pages)
    write_json(REPORT / f"{key}.json", dict(config=asdict(config), groups=output))
    return output


def audit_baseline(config):
    root = Path("data/baseline")
    records = load_frozen(root, historical("baseline_manifest.json"))
    old = {r["id"]: r for r in json.loads(historical("ocr_runs.json")) if r["method"] == "original"}
    result = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(lambda r: read(root / r["file"], config), records))
    for record, output in zip(records, outputs):
        result.append(dict(id=record["id"], profile=record["profile"],
                           historical=measure(record, old[record["id"]]),
                           selected=measure(record, output)))
    groups = {}
    for profile in ("clean", "blur", "low_contrast"):
        groups[profile] = {setting: {order: aggregate([r[setting][order] for r in result if r["profile"] == profile])
                                     for order in ("native", "row_order")}
                           for setting in ("historical", "selected")}
    write_json(REPORT / "baseline_ocr.json", dict(pages=result, groups=groups))


def visual():
    choices = [
        ("Baseline clean", Path("data/baseline/001_clean.png")),
        ("Baseline blur", Path("data/baseline/001_blur.png")),
        ("Frozen clean", FROZEN / "001_clean.png"),
        ("Frozen shadow and noise", FROZEN / "001_shadow_noise.png"),
        ("V2 clean, right aligned", V2 / "001_clean.png"),
        ("V2 shadow and noise", V2 / "001_shadow_noise.png"),
    ] + [(f"V2 {style}", V2 / f"{i:03d}_clean.png") for i, style in enumerate(STYLES)]
    sheet = Image.new("RGB", (1140, 4*280), "white")
    draw = ImageDraw.Draw(sheet)
    stats = {}
    for n, (label, path) in enumerate(choices):
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        stats[label] = dict(file=str(path), mean=float(im.mean()), sd=float(im.std()),
                            black_fraction=float(np.mean(im == 0)), white_fraction=float(np.mean(im == 255)),
                            shadow_patch_mean=float(im[:20, 190:260].mean()),
                            shadow_patch_sd=float(im[:20, 190:260].std()),
                            laplacian=float(cv2.Laplacian(im, cv2.CV_64F).var()))
        x, y = n%3*380, n//3*280
        draw.text((x+4, y+1), label, fill="black")
        sheet.paste(Image.fromarray(im).resize((377, 253)), (x, y+21))
    sheet.save(REPORT / "visual_audit.png")
    write_json(REPORT / "visual_stats.json", stats)


def prepare(frozen):
    specs = [(r["original"], r["family"], r["split"]) for r in frozen if r["profile"] == "clean"]
    version2 = generate(V2, specs, PROFILES, pilot=True, renderer=render_v2, degradation=degrade_v2)
    validate(version2)
    original_truth = {r["id"]: r["values"] for r in frozen}
    assert all(r["values"] == original_truth[r["id"]] for r in version2)
    compressed(REPORT / "v2_manifest.json.gz", version2)
    write_json(REPORT / "v2_registry.json", dict(dataset_version="pilot-v2", historical_commit=BASELINE,
                                                families=[dict(id=i, style=STYLES[i%len(STYLES)],
                                                               split=next(s for s, ids in SPLITS.items() if i in ids),
                                                               layout_seed=2300+i) for i in range(30)]))
    visual()
    return version2



def shadow_control(frozen, config):
    """Change the shadow model while preserving the original pixels and reference."""
    sample = [r for r in frozen if r["profile"] == "clean" and r["split"] == "train" and r["original"] < 9]
    pages = []
    with tempfile.TemporaryDirectory() as folder:
        for record in sample:
            old_path = FROZEN / record["file"].replace("_clean", "_shadow_noise")
            clean = cv2.imread(str(FROZEN / record["file"]), cv2.IMREAD_GRAYSCALE)
            new, _ = degrade_v2(clean, "shadow_noise", record["original"])
            new_path = Path(folder) / record["file"]
            assert cv2.imwrite(str(new_path), new)
            measurements = {}
            for name, path in (("v1_shadow", old_path), ("v2_shadow_same_layout", new_path)):
                measurements[name] = measure(record, read(path, config))["row_order"]
            pages.append(dict(id=record["id"], **measurements))
    write_json(REPORT / "shadow_control.json", dict(split="train", pages=pages, metrics={
        name: aggregate([p[name] for p in pages]) for name in ("v1_shadow", "v2_shadow_same_layout")
    }))


def run(retune=False, v2_only=False):
    cv2.setNumThreads(1)
    frozen = frozen_inputs()
    validate(frozen)
    if retune:
        tune(frozen, FROZEN)
    config = Configuration(**json.loads((REPORT / "training_grid.json").read_text())["winner"])
    version2 = prepare(frozen)
    if not v2_only:
        audit_baseline(config)
        shadow_control(frozen, config)
        evaluate(FROZEN, frozen, config, "frozen_v1")
        evaluate(FROZEN, [r for r in frozen if r["profile"] == "rotation"],
                 replace(config, deskew=not config.deskew), "frozen_rotation_ablation")
    evaluate(V2, version2, config, "pilot_v2")


if __name__ == "__main__":
    import sys

    run(retune="--retune" in sys.argv, v2_only="--v2-only" in sys.argv)
