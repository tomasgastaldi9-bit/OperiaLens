"""Budgeted document-grouped adaptation of the pinned LayoutLM encoder."""
import argparse
import gc
import json
import os
import resource
from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from operia.dataset import FIELDS, write_json
from operia.features import load_tables, packed_json
from operia.layoutlm_embeddings import complete_subwords, corpus, from_checkpoint, plan_page
from operia.logistic_metrics import candidate_metrics, group_candidates
from operia.lora import LoRALinear
from operia.model_protocol import grouped_folds
from operia.peft_control import BASE, OUT, report
from operia.ranking_experiment import policy_table, rule_choices
from operia.ranking_audit import ranking_metrics

MODES = ("frozen", "last_layer", "lora")
SEED = 910
PER_FAMILY = 2
EPOCHS = 1
THREADS = 2
RANK = 4
ALPHA = 8
DROPOUT = .05
RATES = {"frozen": 0., "last_layer": 2e-5, "lora": 2e-4}
HEAD_RATE = .001


@dataclass
class Page:
    id: str
    original: int
    family: int
    split: str
    tokens: torch.Tensor
    boxes: torch.Tensor
    word_pool: torch.Tensor
    label_pool: torch.Tensor
    context: torch.Tensor
    indices: np.ndarray
    labels: torch.Tensor
    preparation_ms: float


def pooling_weights(plan):
    n, t = len(plan["spans"]), len(plan["ids"])
    words, labels = np.zeros((n,t), np.float32), np.zeros((n,t), np.float32)
    context = np.zeros((n,len(FIELDS)+2), np.float32)
    for i, (span, anchor, field) in enumerate(plan["spans"]):
        context[i,FIELDS.index(field)] = 1
        for j, (indices, matrix) in enumerate(((span,words),(anchor,labels))):
            ids = complete_subwords(indices,plan["all_positions"],t-1)
            if ids:
                matrix[i,ids] = 1/len(ids)
                context[i,len(FIELDS)+j] = 1
    return tuple(torch.from_numpy(v) for v in (words, labels, context))


def pages_for(tables, tokenizer):
    documents = {d["id"]:d for table in tables.values() for d in table["documents"]}
    groups = defaultdict(list)
    for split, table in tables.items():
        for i,r in enumerate(table["metadata"]):
            groups[split,r["image_id"]].append(i)
    pages = []
    for p in corpus():
        start = perf_counter()
        section = tables[p["split"]]
        ix = np.asarray(groups[p["split"],p["id"]],dtype=int)
        if len(ix) != len(p["candidates"]):
            raise ValueError("Page evidence and candidate row count differ")
        assert all(section["metadata"][i]["candidate_index"] == j for j,i in enumerate(ix))
        plan = plan_page(p["tokens"],p["candidates"],tokenizer)
        word, label, context = pooling_weights(plan)
        record = documents[p["id"]]
        tokens = torch.tensor([plan["ids"]])
        boxes = torch.tensor([plan["boxes"]])
        elapsed = (perf_counter()-start)*1000
        pages.append(Page(p["id"],record["original"],record["family"],p["split"],tokens,boxes,word,label,context,
                          ix,torch.tensor([section["y"][i] for i in ix],dtype=torch.float32),elapsed))
    return pages


class Model(nn.Module):
    def __init__(self, encoder, mode):
        super().__init__()
        self.encoder = encoder
        self.mode = mode
        self.head = nn.Linear(2*encoder.config.hidden_size+len(FIELDS)+2,1)
        nn.init.normal_(self.head.weight,std=.01)
        nn.init.zeros_(self.head.bias)
        last = encoder.encoder.layer[-1]
        encoder.requires_grad_(False)
        if mode == "last_layer":
            last.requires_grad_(True)
        elif mode == "lora":
            attention = last.attention.self
            attention.query = LoRALinear(attention.query,RANK,ALPHA,DROPOUT)
            attention.value = LoRALinear(attention.value,RANK,ALPHA,DROPOUT)
        elif mode != "frozen":
            raise ValueError(mode)

    def forward(self, page):
        hidden = self.encoder(input_ids=page.tokens,bbox=page.boxes,
                              attention_mask=torch.ones_like(page.tokens)).last_hidden_state[0]
        inputs = torch.cat((page.word_pool @ hidden,page.label_pool @ hidden,page.context),dim=1)
        return self.head(inputs).squeeze(-1)

    def set_train_mode(self):
        self.eval()
        self.head.train()
        if self.mode == "lora":
            attention = self.encoder.encoder.layer[-1].attention.self
            attention.query.train()
            attention.value.train()


def new_model(mode, seed, verify=False):
    torch.manual_seed(seed)
    encoder, tokenizer, lock = from_checkpoint()
    model = Model(encoder,mode)
    if verify:
        assert all(not p.requires_grad for n,p in model.named_parameters()
                   if n.startswith("encoder.") and ".encoder.layer." not in n)
    return model, tokenizer, lock


def select_pages(pages, families, seed):
    """Two distinct originals per fit family, one whole page per original."""
    rng = np.random.default_rng(seed)
    output = []
    for family in sorted(families):
        by_original = defaultdict(list)
        for p in pages:
            if p.split == "train" and p.family == family and bool((p.labels >= 0).any()):
                by_original[p.original].append(p)
        originals = rng.permutation(sorted(by_original))[:PER_FAMILY]
        for original in originals:
            options = sorted(by_original[original],key=lambda p:p.id)
            output.append(options[int(rng.integers(len(options)))])
    return [output[i] for i in rng.permutation(len(output))]


def fit_and_measure(model, pages, epochs=EPOCHS, audit=False):
    model.set_train_mode()
    base = [p for p in model.encoder.parameters() if p.requires_grad]
    groups = [{"params":model.head.parameters(),"lr":HEAD_RATE}]
    if base:
        groups.append({"params":base,"lr":RATES[model.mode]})
    opt = torch.optim.AdamW(groups,weight_decay=.01)
    records, grads = [], []
    started = perf_counter()
    for _ in range(epochs):
        for page in pages:
            take = page.labels >= 0
            if not bool(take.any()):
                continue
            tick = perf_counter()
            opt.zero_grad(set_to_none=True)
            logits = model(page)
            loss = nn.functional.binary_cross_entropy_with_logits(logits[take],page.labels[take])
            loss.backward()
            if audit:
                audit_row = defaultdict(float)
                for name,p in model.named_parameters():
                    if not p.requires_grad:
                        assert p.grad is None
                    elif p.grad is not None:
                        assert torch.isfinite(p.grad).all()
                        group = ("head" if name.startswith("head.") else
                                 "lora_a" if name.endswith(".a") else "lora_b" if name.endswith(".b") else "encoder")
                        audit_row[group] += p.grad.square().sum().item()
                grads.append({k:v**.5 for k,v in audit_row.items()})
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            opt.step()
            records.append(dict(id=page.id,family=page.family,known=int(take.sum()),loss=loss.item(),
                                step_ms=(perf_counter()-tick)*1000))
    return dict(seconds=perf_counter()-started,records=records,gradients=grads,
                median_step_ms=float(np.median([p["step_ms"] for p in records])))


def counts(model):
    return dict(total=sum(p.numel() for p in model.parameters()),
                trained=sum(p.numel() for p in model.parameters() if p.requires_grad),
                encoder_trained=sum(p.numel() for p in model.encoder.parameters() if p.requires_grad))


def predict(model,pages,size):
    model.eval()
    scores = np.full(size,np.nan)
    elapsed = []
    with torch.inference_mode():
        for page in pages:
            start = perf_counter()
            logits = model(page)
            elapsed.append(page.preparation_ms+(perf_counter()-start)*1000)
            assert np.isnan(scores[page.indices]).all()
            scores[page.indices] = torch.sigmoid(logits).numpy()
    return scores,dict(pages=len(pages),median_ms=float(np.median(elapsed)),p95_ms=float(np.quantile(elapsed,.95)))


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def smoke(mode):
    model, tokenizer, lock = new_model(mode,SEED,True)
    tables = load_tables()
    pages = select_pages(pages_for(tables,tokenizer),{0,1,2},SEED)[:3]
    memory_before = rss()
    fit = fit_and_measure(model,pages,audit=True)
    _, inference = predict(model,pages,len(tables["train"]["y"]))
    assert all(g["head"] > 0 for g in fit["gradients"])
    if mode == "last_layer":
        assert any(g["encoder"] > 0 for g in fit["gradients"])
    elif mode == "lora":
        assert fit["gradients"][0]["lora_a"] == 0 and fit["gradients"][0]["lora_b"] > 0
        assert any(g["lora_a"] > 0 for g in fit["gradients"][1:])
    write_json(OUT/f"{mode}_smoke.json",dict(source=BASE,revision=lock["revision"],mode=mode,
        params=counts(model),pre_training_peak_mib=memory_before,peak_rss_mib=rss(),fit=fit,inference=inference))


def run(mode):
    smoke_record = json.loads((OUT/f"{mode}_smoke.json").read_text())
    tables = load_tables()
    train, val = tables["train"],tables["validation"]
    model, tokenizer, lock = new_model(mode,SEED)
    assert lock["revision"] == smoke_record["revision"]
    pages = pages_for(tables,tokenizer)
    assert len(pages) == 500 and sum(len(p.indices) for p in pages) == 18073
    assert {p.family for p in pages if p.split == "train"} == set(range(18))
    oof = np.full(len(train["y"]),np.nan)
    folds = []
    for fold, (fi,hi) in enumerate(grouped_folds(train["documents"],5,seed=6)):
        ff = {train["documents"][i]["family"] for i in fi}
        hf = {train["documents"][i]["family"] for i in hi}
        assert ff.isdisjoint(hf)
        if fold:
            model,_,_ = new_model(mode,SEED+fold)
        fit = fit_and_measure(model,select_pages(pages,ff,SEED+fold))
        held = [p for p in pages if p.split == "train" and p.family in hf]
        scores, latency = predict(model,held,len(oof))
        finite = np.isfinite(scores)
        assert np.isnan(oof[finite]).all()
        oof[finite] = scores[finite]
        folds.append(dict(fold=fold,seed=SEED+fold,fit_families=sorted(ff),held_families=sorted(hf),
                          fit=fit,inference=latency))
        del model
        gc.collect()
    assert np.isfinite(oof).all()
    ranking = group_candidates(train["metadata"],oof)
    policy,trials = policy_table(ranking,train)
    fallback,_ = policy_table(ranking,train,rule_choices(train))
    model,_,_ = new_model(mode,SEED+100)
    selected_pages = select_pages(pages,set(range(18)),SEED+100)
    fit = fit_and_measure(model,selected_pages)
    scores, latency = predict(model,[p for p in pages if p.split == "validation"],len(val["y"]))
    assert np.isfinite(scores).all()
    diagnostic,predictions = report(val,scores,policy)
    path = OUT/f"{mode}_additional.safetensors"
    peak_fit_and_inference = rss()
    replay,_,_ = new_model(mode,SEED+200)
    baseline = dict(replay.named_parameters())
    weights = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            value = parameter.detach().cpu()
            if mode == "last_layer" and name.startswith("encoder."):
                value = value - baseline[name].detach()
            weights[name] = value.contiguous()
    save_file(weights,path,metadata={"base_revision":lock["revision"],"mode":mode,
              "last_layer_encoder_format":"base_delta_float32" if mode=="last_layer" else "not_applicable"})
    loaded = load_file(path)
    assert set(loaded) == {n for n,p in replay.named_parameters() if p.requires_grad}
    for name, value in loaded.items():
        if mode=="last_layer" and name.startswith("encoder."):
            loaded[name] = baseline[name].detach() + value
    replay.load_state_dict(loaded,strict=False)
    one = next(p for p in pages if p.split == "validation" and len(p.indices))
    check,_ = predict(replay,[one],len(scores))
    np.testing.assert_allclose(check[one.indices],scores[one.indices],atol=1e-7)
    write_json(OUT/f"{mode}.json",dict(source=BASE,revision=lock["revision"],mode=mode,
        configuration=dict(per_family=PER_FAMILY,epochs=EPOCHS,head_rate=HEAD_RATE,encoder_rate=RATES[mode],
                           threads=THREADS,weight_decay=.01,rank=RANK,alpha=ALPHA,dropout=DROPOUT),
        folds=folds,policy=policy,trials=trials,fallback=fallback,
        oof_ranking=ranking_metrics(train,ranking),oof_candidate=candidate_metrics(np.asarray(train["y"]),oof),
        fit=fit,inference=latency,params=counts(model),artifact_bytes=path.stat().st_size,
        peak_rss_mib=peak_fit_and_inference,peak_with_replay_rss_mib=rss(),diagnostic=diagnostic,validation_meaning="reused validation, descriptive only"))
    packed_json(OUT/f"{mode}_scores.json.gz",dict(oof=oof.tolist(),validation=scores.tolist(),fields=predictions))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=MODES)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    OUT.mkdir(parents=True,exist_ok=True)
    (smoke if args.smoke else run)(args.mode)


if __name__ == "__main__":
    main()
