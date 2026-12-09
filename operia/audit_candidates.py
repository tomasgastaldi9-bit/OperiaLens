"""Model-facing candidate features, deterministic rules, and supervised audit."""
from collections import Counter
from statistics import mean, median

from operia.audit_ocr import rows
from operia.dataset import FIELDS, SIZE
from operia.extraction import match_label, normalize
from operia.pilot import overlap


def union(tokens, key="box"):
    boxes = [t.get(key, t["box"]) for t in tokens]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def center(box):
    return (box[0] + box[2])/2, (box[1] + box[3])/2


def label_spans(groups):
    for i, group in enumerate(groups):
        for end, token in enumerate(group):
            if not token["text"].endswith((":", ";")):
                continue
            matches = []
            for start in range(max(0, end-3), end+1):
                span = group[start:end+1]
                label = " ".join(t["text"] for t in span)[:-1]
                field, edits = match_label(label.casefold())
                if field:
                    matches.append((edits, -len(span), field, label, union(span)))
            if matches:
                edits, _, field, label, box = min(matches)
                yield dict(field=field, edits=edits, text=label, box=box, row=i)


def label_relation(label, box, height):
    anchor = label["box"]
    x, y = center(box)
    ax, ay = center(anchor)
    return dict(dx=(x-ax)/height, dy=(y-ay)/height,
                right_gap=(box[0]-anchor[2])/height,
                below_gap=(box[1]-anchor[3])/height,
                left_offset=(box[0]-anchor[0])/height)


def within_rules(relation):
    if relation is None:
        return False
    if abs(relation["dy"]) <= .85 and -.2 <= relation["right_gap"] <= 26:
        return True
    return .75 < relation["dy"] <= 3.5 and abs(relation["left_offset"]) <= 2


def candidates(tokens):
    if not tokens:
        return []
    groups = rows(tokens)
    labels = list(label_spans(groups))
    height = max(1, median(t["box"][3]-t["box"][1] for t in tokens))
    output = []
    for row, group in enumerate(groups):
        for left in range(len(group)):
            for right in range(left+1, min(left+6, len(group)+1)):
                span = group[left:right]
                if any(b["box"][0]-a["box"][2] > 2.5*height for a, b in zip(span, span[1:])):
                    break
                raw = " ".join(t["text"] for t in span)
                box = union(span)
                orig = union(span, "image_box")
                confidences = [t["confidence"] for t in span]
                for field in FIELDS:
                    value = normalize(field, raw)
                    if value is None:
                        continue
                    anchors = []
                    for label in labels:
                        if label["field"] == field:
                            relation = label_relation(label, box, height)
                            anchors.append((label, relation))
                    anchors.sort(key=lambda pair: (not within_rules(pair[1]), pair[0]["edits"],
                                                   abs(pair[1]["dy"])*3+abs(pair[1]["right_gap"])))
                    label, relation = anchors[0] if anchors else (None, None)
                    rejection = ("missing_label" if not label else
                                 None if within_rules(relation) else "outside_label_geometry")
                    output.append(dict(field=field, value=value, raw=raw, box=orig, corrected_box=box,
                                       features=dict(row=row, row_count=len(groups), token_count=len(span),
                                                     character_count=len(raw), digit_count=sum(ch.isdigit() for ch in raw),
                                                     mean_confidence=mean(confidences), min_confidence=min(confidences),
                                                     left=box[0]/SIZE[0], top=box[1]/SIZE[1],
                                                     width=(box[2]-box[0])/SIZE[0], height=(box[3]-box[1])/SIZE[1],
                                                     label=label["text"] if label else None,
                                                     label_edits=label["edits"] if label else None,
                                                     matching_labels=len(anchors), label_relation=relation),
                                       rule_rejection=rejection))
    return output


def overlapping_text(tokens, evidence):
    box = evidence["box"]
    matched = []
    for token in tokens:
        x, y = center(token.get("image_box", token["box"]))
        if box[0] - 2 <= x <= box[2] + 2 and box[1] - 2 <= y <= box[3] + 2:
            matched.append(token)
    return " ".join(t["text"] for t in sorted(matched, key=lambda t: t["box"][0]))


def audit(record, tokens):
    proposed = candidates(tokens)
    oracle = candidates(record["tokens"])
    counts = Counter()
    diagnostics = []
    for cand in proposed:
        cand["positive"] = any(cand["field"] == ref["field"] and cand["value"] == ref["value"]
                               and overlap(cand["box"], ref["box"]) for ref in record["evidence"])
        cand["supervised_label"] = (None if record["values"][cand["field"]] is None
                                    else int(cand["positive"]))
    for field, truth in record["values"].items():
        if truth is None:
            counts["unscored_null"] += 1
            continue
        counts["expected"] += 1
        evidence = [e for e in record["evidence"] if e["field"] == field and e["value"] == truth]
        matches = [c for c in proposed if c["field"] == field and c["positive"]]
        retained = [c for c in matches if c["rule_rejection"] is None]
        scores = [c for c in proposed if c["field"] == field and c["rule_rejection"] is None]
        counts["before_filters"] += bool(matches)
        counts["after_filters"] += bool(retained)
        aligned = [overlapping_text(tokens, e) for e in evidence]
        rendered = [overlapping_text(record["tokens"], e) for e in evidence]
        if not evidence or not any(rendered):
            cause = "reference_geometry"
        elif retained:
            cause = "selected_correct" if {c["value"] for c in scores} == {truth} else "selection"
        elif matches:
            cause = "filtering"
        elif any(normalize(field, text) == truth for text in aligned):
            cause = ("alignment" if any(c["field"] == field and c["value"] == truth for c in proposed)
                     else "candidate_generation")
        elif any(c["field"] == field and c["value"] == truth for c in proposed):
            cause = "alignment_or_repeated_elsewhere"
        elif any(normalize(field, text) is None and text in rendered for text in aligned if text):
            cause = "normalization"
        elif not any(c["field"] == field and c["value"] == truth and
                     any(overlap(c["box"], e["box"]) for e in evidence) for c in oracle):
            cause = "oracle_generation_or_alignment"
        else:
            cause = "ocr_recognition_or_segmentation"
        counts[cause] += 1
        if cause != "selected_correct":
            diagnostics.append(dict(field=field, cause=cause, truth=truth, aligned_ocr=aligned, rendered=rendered))
    return proposed, dict(counts), diagnostics
