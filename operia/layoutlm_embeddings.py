"""Cache frozen OCR document embeddings with controlled layout ablation."""
import argparse
import gzip
import json
import os
import resource
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import transformers
from tokenizers import __version__ as tokenizers_version
from transformers import BertTokenizerFast, LayoutLMConfig, LayoutLMModel

from operia.audit_candidates import label_spans
from operia.audit_ocr import rows
from operia.dataset import FIELDS, SIZE, write_json
from operia.features import packed_json
from operia.layoutlm_checkpoint import OUT, checksum, restore
from operia.ranking_audit import frozen

CACHE = Path("data/session09")
MODES = ("neutral", "layout")
MAX_TOKENS = 512
SMOKE_IDS = ("001_clean", "002_rotation", "004_shadow_noise", "008_jpeg_low_resolution")


def harden(model):
    model.cpu().eval().requires_grad_(False)
    return model


def load_tokenizer(directory):
    tokenizer_json = directory/"tokenizer.json"
    return BertTokenizerFast(vocab_file=str(directory/"vocab.txt"),
                                  tokenizer_file=str(tokenizer_json) if tokenizer_json.exists() else None,
                                  do_lower_case=True, model_max_length=MAX_TOKENS)


def from_checkpoint():
    lock, directory = restore()
    config = LayoutLMConfig.from_pretrained(directory, local_files_only=True)
    tokenizer = load_tokenizer(directory)
    model, loading = LayoutLMModel.from_pretrained(directory, config=config, local_files_only=True,
                use_safetensors=lock["weight"].endswith(".safetensors"), weights_only=True,
                output_loading_info=True)
    if any(loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Encoder checkpoint incomplete: {loading}")
    return harden(model), tokenizer, lock


def normalize_box(box, width=SIZE[0], height=SIZE[1]):
    x0, y0, x1, y1 = box
    clamped = [int(round(1000*value/side)) for value, side in zip(box, (width, height, width, height), strict=True)]
    clipped = [min(1000, max(0, value)) for value in clamped]
    if x1 < x0 or y1 < y0:
        raise ValueError("Reversed OCR bounding box")
    return clipped


def inside(token, box, tolerance=1.):
    a,b,c,d = token["box"]
    return (box[0]-tolerance <= (a+c)/2 <= box[2]+tolerance
            and box[1]-tolerance <= (b+d)/2 <= box[3]+tolerance)


def plan_page(tokens, candidates, tokenizer, limit=MAX_TOKENS):
    groups = rows(tokens)
    words = [token for row in groups for token in row]
    labels = defaultdict(list)
    for label in label_spans(groups):
        indices = [i for i,t in enumerate(words) if inside(t, label["box"])]
        if indices:
            labels[label["field"]].append(indices)
    encoded = tokenizer([t["text"] for t in words], is_split_into_words=True, truncation=False,
                        return_tensors=None, return_attention_mask=False, verbose=False)
    all_ids, all_words = encoded["input_ids"], encoded.word_ids()
    positions = defaultdict(list)
    for i, word in enumerate(all_words):
        if word is not None:
            positions[word].append(i)
    truncated = len(all_ids) > limit
    ids = all_ids if not truncated else [*all_ids[:limit-1], all_ids[-1]]
    word_ids = all_words if not truncated else [*all_words[:limit-1], None]
    boxes = [normalize_box(words[w]["box"]) if w is not None else [0]*4 for w in word_ids]
    spans = []
    for candidate in candidates:
        members = [i for i,t in enumerate(words) if inside(t, candidate["corrected_box"])]
        scanned = " ".join(words[i]["text"] for i in members)
        if " ".join(scanned.split()).casefold() != " ".join(candidate["raw"].split()).casefold():
            members = []
        # Same anchor in both ablations, selected by token distance rather than a box distance.
        anchor = min(labels[candidate["field"]], key=lambda ix: abs(ix[-1]-members[0]), default=[]) if members else []
        spans.append((members, anchor, candidate["field"]))
    return dict(ids=ids, boxes=boxes, spans=spans, word_ids=word_ids, all_positions=dict(positions),
                tokens_before=len(all_ids), words=len(words), truncated=truncated)


def complete_subwords(words, positions, usable):
    ids = [i for w in words for i in positions.get(w, [])]
    if not words or any(not positions.get(w) for w in words) or any(i >= usable for i in ids):
        return []
    return ids


def contextual(model, plan, mode):
    if mode not in MODES:
        raise ValueError(mode)
    tokens = torch.tensor([plan["ids"]], dtype=torch.long)
    layout = torch.tensor([plan["boxes"]], dtype=torch.long)
    if mode == "neutral":
        layout = torch.zeros_like(layout)
    with torch.inference_mode():
        return model(input_ids=tokens, attention_mask=torch.ones_like(tokens), bbox=layout).last_hidden_state[0].numpy()


def pool(plan, hidden):
    width = hidden.shape[1]
    matrix = np.zeros((len(plan["spans"]), width*2 + len(FIELDS)+2), dtype=np.float32)
    audit = []
    for i, (span, label, field) in enumerate(plan["spans"]):
        # Exclude the final SEP. A span cut at the token boundary becomes an explicit missing representation.
        span_ids = complete_subwords(span, plan["all_positions"], len(plan["ids"])-1)
        label_ids = complete_subwords(label, plan["all_positions"], len(plan["ids"])-1)
        if span_ids:
            matrix[i,:width] = hidden[span_ids].mean(0)
        if label_ids:
            matrix[i,width:2*width] = hidden[label_ids].mean(0)
        matrix[i,2*width+FIELDS.index(field)] = 1
        matrix[i,-2:] = [bool(span_ids), bool(label_ids)]
        audit.append(dict(span_words=span, label_words=label, span_subwords=span_ids, label_subwords=label_ids))
    return matrix, audit


def corpus():
    # This artifact's manifest is already frozen by the candidate export. Read only inference inputs.
    rows = json.loads(gzip.decompress(frozen("reports/session41/pilot_v2_pages.json.gz")))
    if any(page["split"] not in {"train", "validation"} for page in rows):
        raise ValueError("Reserved families cannot enter the encoder")
    return [dict(id=p["id"], split=p["split"], profile=p["profile"],
                 tokens=[dict(text=t["text"], box=t["box"]) for t in p["ocr"]["tokens"]],
                 candidates=[{k:c[k] for k in ("field", "raw", "corrected_box")} for c in p["candidates"]])
            for p in rows]


def feature_cache(model, tokenizer, pages):
    buffers = defaultdict(list)
    timings, mapping = [], []
    for page in pages:
        start = perf_counter()
        plan = plan_page(page["tokens"], page["candidates"], tokenizer)
        tok = (perf_counter()-start)*1000
        record = dict(id=page["id"], split=page["split"], profile=page["profile"], tokenization_ms=tok,
                      words=plan["words"], input_tokens=len(plan["ids"]), tokens_before=plan["tokens_before"],
                      truncated=plan["truncated"])
        for mode in MODES:
            start = perf_counter()
            hidden = contextual(model, plan, mode)
            enc = (perf_counter()-start)*1000
            start = perf_counter()
            x, audit = pool(plan, hidden)
            pooling = (perf_counter()-start)*1000
            record[f"{mode}_encoder_ms"] = enc
            record[f"{mode}_pool_ms"] = pooling
            record[f"{mode}_end_to_end_ms"] = tok+enc+pooling
            buffers[(page["split"],mode)].append(x)
        mapping.append(dict(id=page["id"], split=page["split"], word_ids=plan["word_ids"], candidates=audit))
        record.update(candidates=len(audit), matched=sum(bool(row["span_subwords"]) for row in audit),
                      with_label=sum(bool(row["label_subwords"]) for row in audit))
        timings.append(record)
    return {key: np.vstack(chunks) for key, chunks in buffers.items()}, timings, mapping


def run(smoke, threads=2):
    if threads < 1:
        raise ValueError("CPU threads must be positive")
    torch.set_num_threads(threads)
    tokenizer_threads = os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    start = perf_counter()
    model, tokenizer, checkpoint = from_checkpoint()
    load_seconds = perf_counter()-start
    pages = corpus()
    if smoke:
        pages = [p for p in pages if p["split"] == "train" and p["id"] in SMOKE_IDS]
        assert len(pages) == len(SMOKE_IDS)
    else:
        smoke_record = json.loads((OUT/"smoke.json").read_text())
        if smoke_record["revision"] != checkpoint["revision"] or smoke_record["threads"] != threads:
            raise ValueError("Run the training-only smoke test for this revision and thread count first")
    matrices, timings, mapping = feature_cache(model, tokenizer, pages)
    metrics = dict(checkpoint=checkpoint["repository"], revision=checkpoint["revision"],
                   threads=threads, torch=str(torch.__version__), transformers=transformers.__version__,
                   tokenizers=tokenizers_version, tokenizer_parallelism=tokenizer_threads,
                   encoder_parameters=sum(p.numel() for p in model.parameters()),
                   trainable_encoder_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   load_seconds=load_seconds, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                   pages=timings)
    for mode in MODES:
        times = [p[f"{mode}_end_to_end_ms"] for p in timings]
        metrics[f"{mode}_median_ms"] = median(times)
        metrics[f"{mode}_p95_ms"] = float(np.quantile(times,.95))
    if smoke:
        write_json(OUT/"smoke.json", metrics)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    for (split, mode), matrix in matrices.items():
        dest = CACHE/f"{split}_{mode}.npy"
        with tempfile.NamedTemporaryFile(dir=CACHE, suffix=".npy", delete=False) as pending:
            np.save(pending, matrix, allow_pickle=False)
        os.replace(pending.name, dest)
    packed_json(OUT/"subword_mapping.json.gz", mapping)
    metrics["cache"] = {file.name: dict(sha256=checksum(file), bytes=file.stat().st_size)
                        for file in sorted(CACHE.glob("*.npy"))}
    write_json(OUT/"embeddings.json", metrics)


def audit_tokenizer():
    checkpoint, directory = restore(include_weights=False)
    tokenizer = load_tokenizer(directory)
    counts = defaultdict(lambda: defaultdict(int))
    elapsed = []
    for page in corpus():
        started = perf_counter()
        plan = plan_page(page["tokens"],page["candidates"],tokenizer)
        elapsed.append((perf_counter()-started)*1000)
        stop = len(plan["ids"])-1
        candidates = plan["spans"]
        stats = dict(pages=1, empty_pages=plan["words"] == 0, truncated_pages=plan["truncated"],
                     candidates=len(candidates), word_aligned=sum(bool(span) for span,_,_ in candidates),
                     span_subwords=sum(bool(complete_subwords(span,plan["all_positions"],stop))
                                       for span,_,_ in candidates),
                     label_subwords=sum(bool(complete_subwords(label,plan["all_positions"],stop))
                                        for _,label,_ in candidates))
        for key in ("overall",page["split"],f'{page["split"]}/{page["profile"]}'):
            for name,value in stats.items():
                counts[key][name] += value
    assert counts["overall"]["pages"] == 500 and counts["overall"]["candidates"] == 18073
    write_json(OUT/"tokenizer_audit.json",dict(revision=checkpoint["revision"],counts=counts,
        median_tokenization_and_alignment_ms=median(elapsed),p95_ms=float(np.quantile(elapsed,.95)),
        measured="official tokenizer and span alignment only; no encoder loaded"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--smoke", action="store_true")
    commands.add_argument("--audit-tokenizer", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.audit_tokenizer:
        audit_tokenizer()
    else:
        run(args.smoke, args.threads)
