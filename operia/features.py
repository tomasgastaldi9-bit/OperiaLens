"""Leakage-controlled feature tables and an explicit train-only transformer."""
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from statistics import median

import numpy as np

from operia.dataset import SIZE, write_json

NUMERIC = (
    "left", "top", "width", "height", "row_fraction", "row_count", "span_tokens",
    "character_count", "digit_fraction", "alpha_fraction", "punctuation_fraction",
    "mean_confidence", "min_confidence", "label_edits", "matching_labels", "label_dx",
    "label_dy", "label_right_gap", "label_below_gap", "label_left_offset",
    "field_candidate_count", "field_distinct_values", "value_support", "confidence_delta",
    "typical_glyph_height_fraction",
)
CATEGORICAL = ("field", "anchor_label", "text_format")
RELATIONS = ("dx", "dy", "right_gap", "below_gap", "left_offset")
UNLABELED = -1


def format_type(text):
    if text.isalpha():
        return "letters"
    if text.isdigit():
        return "digits"
    if text.count("-") == 2 and all(part.isdigit() for part in text.split("-")):
        return "date_like"
    if any(char in text for char in ".,") and any(char.isdigit() for char in text):
        return "decimal_like"
    return "mixed"


def feature_rows(page):
    """Only observations present at inference are eligible here."""
    tokens = page["ocr"]["tokens"]
    text_height = median([max(1, t["box"][3] - t["box"][1]) for t in tokens]) if tokens else 1
    by_field = defaultdict(list)
    for candidate in page["candidates"]:
        by_field[candidate["field"]].append(candidate)
    counters = {field: Counter(c["value"] for c in group) for field, group in by_field.items()}
    field_confidence = {field: max(c["features"]["mean_confidence"] for c in group)
                        for field, group in by_field.items()}
    for c in page["candidates"]:
        f = c["features"]
        field = c["field"]
        text = c["raw"]
        length = max(1, len(text))
        relation = f["label_relation"] or {}
        x1, y1, x2, y2 = c["corrected_box"]
        numeric = [
            x1/SIZE[0], y1/SIZE[1], (x2-x1)/SIZE[0], (y2-y1)/SIZE[1],
            f["row"]/max(1, f["row_count"]-1), f["row_count"], f["token_count"], len(text),
            sum(t.isdigit() for t in text)/length, sum(t.isalpha() for t in text)/length,
            sum(not (t.isspace() or t.isalnum()) for t in text)/length,
            f["mean_confidence"]/100, f["min_confidence"]/100,
            f["label_edits"], f["matching_labels"],
            *(relation.get(key) for key in RELATIONS),
            len(by_field[field]), len(counters[field]), counters[field][c["value"]],
            (f["mean_confidence"]-field_confidence[field])/100, text_height/SIZE[1],
        ]
        yield (dict(zip(NUMERIC, numeric, strict=True)) |
               dict(zip(CATEGORICAL, (field, f["label"], format_type(text)), strict=True)))


def load_tables():
    from operia.jpeg_study import historical

    source = json.loads(gzip.decompress(historical("pilot_v2_pages.json.gz")))
    manifest = json.loads(gzip.decompress(historical("v2_manifest.json.gz")))
    references = {r["id"]: r for r in manifest}
    registry = json.loads(historical("v2_registry.json"))
    families = {f["id"]: f["split"] for f in registry["families"]}
    assert len(references) == len(source) == 500
    assert len({page["id"] for page in source}) == 500
    split_sets = {split: {"family": set(), "original": set(), "sha256": set()} for split in ("train", "validation")}
    tables = {split: {"raw": [], "y": [], "metadata": [], "documents": []} for split in split_sets}
    for page in source:
        r = references[page["id"]]
        split = page["split"]
        assert split in tables and split == r["split"] == families[r["family"]]
        assert page["family"] == r["family"]
        for key in split_sets[split]:
            split_sets[split][key].add(r[key])
        table = tables[split]
        table["documents"].append({k: r[k] for k in ("id", "family", "original", "profile", "values", "evidence")})
        for index, (candidate, raw) in enumerate(zip(page["candidates"], feature_rows(page), strict=True)):
            label = candidate["supervised_label"]
            assert label in (None, 0, 1)
            table["y"].append(UNLABELED if label is None else label)
            table["raw"].append(raw)
            table["metadata"].append(dict(image_id=r["id"], original=r["original"], family=r["family"],
                                          profile=r["profile"], candidate_index=index, field=candidate["field"],
                                          value=candidate["value"], raw=candidate["raw"], box=candidate["box"],
                                          rule_rejection=candidate["rule_rejection"]))
    assert all(not split_sets["train"][key] & split_sets["validation"][key] for key in split_sets["train"])
    assert [len(t["documents"]) for t in tables.values()] == [400, 100]
    for split, table in tables.items():
        table["split"] = split
    return tables


def numeric_matrix(rows):
    return np.asarray([[np.nan if row[key] is None else row[key] for key in NUMERIC] for row in rows],
                      dtype=np.float64).reshape(-1, len(NUMERIC))


@dataclass
class Transformer:
    medians: list
    means: list
    scales: list
    categories: dict

    @classmethod
    def fit(cls, table):
        if table["split"] != "train":
            raise ValueError("Feature transformations may only be fitted on training")
        eligible = [row for row, label in zip(table["raw"], table["y"], strict=True) if label != UNLABELED]
        if not eligible:
            raise ValueError("No labeled training candidates")
        values = numeric_matrix(eligible)
        medians = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in values.T])
        filled = np.where(np.isfinite(values), values, medians)
        scales = filled.std(axis=0, ddof=0)
        scales[scales == 0] = 1
        vocab = {key: sorted({row[key] for row in eligible if row[key] is not None}) for key in CATEGORICAL}
        return cls(medians.tolist(), filled.mean(axis=0).tolist(), scales.tolist(), vocab)

    @property
    def columns(self):
        names = list(NUMERIC) + [f"{name}__missing" for name in NUMERIC]
        for key in CATEGORICAL:
            names += [f"{key}={value}" for value in self.categories[key]]
            names += [f"{key}=<MISSING>", f"{key}=<UNKNOWN>"]
        return names

    def transform(self, rows):
        values = numeric_matrix(rows)
        missing = ~np.isfinite(values)
        filled = np.where(missing, self.medians, values)
        parts = [(filled - self.means)/self.scales, missing]
        for key in CATEGORICAL:
            categories = {value: index for index, value in enumerate(self.categories[key])}
            width = len(categories) + 2
            encoded = np.zeros((len(rows), width), dtype=np.float64)
            for i, row in enumerate(rows):
                value = row[key]
                index = width-2 if value is None else categories.get(value, width-1)
                encoded[i, index] = 1
            parts.append(encoded)
        return np.column_stack(parts).astype(np.float32)


def describe(table):
    rows, labels = table["raw"], table["y"]
    matrix = numeric_matrix(rows)
    distributions = {}
    for name, column in zip(NUMERIC, matrix.T):
        observed = column[np.isfinite(column)]
        if observed.size:
            lo, q1, med, q3, hi = np.quantile(observed, [0, .25, .5, .75, 1])
            iqr = q3-q1
            fence = int(np.sum((observed < q1-1.5*iqr) | (observed > q3+1.5*iqr)))
            distributions[name] = dict(missing=int(np.sum(~np.isfinite(column))), min=lo, q1=q1, median=med,
                                       q3=q3, max=hi, iqr_outliers=fence)
        else:
            distributions[name] = dict(missing=len(rows))
    counts = defaultdict(Counter)
    for meta, label in zip(table["metadata"], labels, strict=True):
        for key in ("overall", f"field/{meta['field']}", f"profile/{meta['profile']}"):
            counts[key][str(label)] += 1
        counts["overall"]["rule_rejected"] += meta["rule_rejection"] is not None
    category_counts = {key: dict(Counter(row[key] if row[key] is not None else "<MISSING>" for row in rows))
                       for key in CATEGORICAL}
    return dict(documents=len(table["documents"]), counts=counts,
                numeric=distributions, categorical=category_counts)


def correlations(table):
    labels = np.array(table["y"])
    x = numeric_matrix(table["raw"])[labels != UNLABELED]
    y = labels[labels != UNLABELED]
    matrix = np.column_stack((x, y))
    names = (*NUMERIC, "target")
    results = []
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            a, b = matrix[:, i], matrix[:, j]
            valid = np.isfinite(a) & np.isfinite(b)
            n = int(valid.sum())
            r = float(np.corrcoef(a[valid], b[valid])[0, 1]) if n > 1 and a[valid].std() and b[valid].std() else None
            results.append(dict(left=names[i], right=names[j], n=n, r=r))
    return results


def packed_json(path, content):
    path.write_bytes(gzip.compress(json.dumps(content, ensure_ascii=False, separators=(",", ":"),
                                              allow_nan=False).encode(), mtime=0))


def export():
    from operia.jpeg_study import BASE, OUT

    OUT.mkdir(parents=True, exist_ok=True)
    tables = load_tables()
    pipeline = Transformer.fit(tables["train"])
    write_json(OUT / "transformer.json", dict(source_commit=BASE, fitted_split="train",
                                             columns=pipeline.columns, parameters=asdict(pipeline)))
    for split, table in tables.items():
        x = pipeline.transform(table["raw"])
        y = np.asarray(table["y"], dtype=np.int8)
        np.savez_compressed(OUT / f"{split}_X.npz", X=x)
        np.savez_compressed(OUT / f"{split}_y.npz", y=y, supervised_mask=y != UNLABELED)
        packed_json(OUT / f"{split}_evaluation.json.gz", {
            "candidates": table["metadata"], "documents": table["documents"],
        })
    summary = {split: describe(table) for split, table in tables.items()}
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(OUT.glob("*.npz"))}
    write_json(OUT / "correlations.json", correlations(tables["train"]))
    write_json(OUT / "features.json", dict(source_commit=BASE, feature_count=len(pipeline.columns),
                                          artifact_hashes=hashes, summary=summary))
    return tables, pipeline, summary
