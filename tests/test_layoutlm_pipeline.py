import numpy as np
import torch
from transformers import BertTokenizerFast, LayoutLMConfig, LayoutLMModel

from operia import layoutlm_embeddings
from operia.layoutlm_embeddings import contextual, feature_cache, harden, normalize_box, plan_page, pool


def tokenizer(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nsub\n##total\n:\n53\n.\n90\n")
    return BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)


def example():
    tokens = [dict(text="Subtotal:", box=[30,20,125,36]), dict(text="53.90", box=[140,20,190,36])]
    candidates = [dict(field="subtotal", raw="53.90", corrected_box=[140,20,190,36]),
                  dict(field="tax", raw="99.90", corrected_box=[140,20,190,36])]
    return tokens, candidates


def test_wordpiece_alignment_partial_truncation_and_unmatched_rows(tmp_path):
    tk = tokenizer(tmp_path)
    tokens, candidates = example()
    plan = plan_page(tokens, candidates, tk)
    assert plan["word_ids"] == [None,0,0,0,1,1,1,None]
    assert plan["boxes"][1] == normalize_box(tokens[0]["box"])
    assert normalize_box([-20,-5,900,600]) == [0,0,1000,1000]
    _, audit = pool(plan, np.ones((len(plan["ids"]), 8)))
    assert audit[0]["span_subwords"] == [4,5,6]
    assert audit[0]["label_subwords"] == [1,2,3]
    assert not audit[1]["span_subwords"]
    cut = plan_page(tokens, candidates, tk, limit=6)
    x, audit = pool(cut, np.ones((len(cut["ids"]),8)))
    assert cut["truncated"] and cut["word_ids"][-1] is None
    assert not audit[0]["span_subwords"] and x[0,-2:].tolist() == [0,1]


def test_local_random_layoutlm_fixture_only_exercises_encoder_pipeline(tmp_path, monkeypatch):
    tk = tokenizer(tmp_path)
    torch.manual_seed(9)
    torch.set_num_threads(1)
    config = LayoutLMConfig(vocab_size=len(tk), hidden_size=12, num_hidden_layers=1,
                            num_attention_heads=3, intermediate_size=24)
    LayoutLMModel(config).save_pretrained(tmp_path, safe_serialization=True)
    lock = dict(weight="model.safetensors")
    monkeypatch.setattr(layoutlm_embeddings, "restore", lambda: (lock,tmp_path))
    model, tk, _ = layoutlm_embeddings.from_checkpoint()
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    tokens, candidates = example()
    plan = plan_page(tokens,candidates,tk)
    assert not np.allclose(contextual(model,plan,"layout"),contextual(model,plan,"neutral"))
    pages = [dict(id="fixture",split="train",profile="clean",tokens=tokens,candidates=candidates),
             dict(id="empty",split="train",profile="clean",tokens=[],candidates=[])]
    matrices, timings, mapping = feature_cache(harden(model),tk,pages)
    assert matrices["train","layout"].shape == (2,33)
    assert [page["id"] for page in mapping] == ["fixture","empty"]
    assert timings[1]["input_tokens"] == 2 and timings[1]["candidates"] == 0
