"""Execute the Transformer lesson with verified experiment artifacts when available."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


def run():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    notebook = nb.v4.new_notebook(cells=[
        md(r"""# Session 9 · Transformers for document intelligence

An OCR word can map to several WordPieces. For example, a tokenizer may split a rare tax label into a prefix and continuation beginning with `##`. The exact split depends on its vocabulary. Token IDs index embedding vectors. A positional embedding describes sequence order; sinusoidal encodings are one alternative. LayoutLM v1 also uses learned embeddings for OCR box coordinates and size. A subword inherits the box of its OCR word. In this experiment, both ablations use the same OCR order, word-to-subword mapping, span and label pooling. Only coordinate inputs change."""),
        md(r"""## Queries, keys and values

For an invoice span $X$, learn projections $Q=XW_Q$, $K=XW_K$, $V=XW_V$. Queries describe what each position seeks; keys describe which positions it could match; values carry information to aggregate. Self-attention uses one input sequence for all three. Scaled dot-product attention is $\mathrm{softmax}(QK^T/\sqrt{d_k})V$, where the softmax acts over keys for each query. Dividing by $\sqrt{d_k}$ controls logit scale as projection width grows. Subtracting the largest logit before exponentiating preserves softmax and avoids overflow. A mask excludes positions by setting their attention logits to minus infinity.

Multi-head attention runs several learned projections in parallel, concatenates the outputs and projects the result. A head can represent a pattern useful for associating an amount with a nearby label, although a displayed attention weight alone does not establish a model's causal rationale."""),
        code("""from operia.attention_numpy import attention, project
import numpy as np
import torch
import torch.nn.functional as F

example = ['Subtotal:', '1774.06', 'Sales tax:']
rng = np.random.default_rng(9)
x = rng.normal(size=(len(example), 4))
q,k,v = project(x, *[rng.normal(size=(4,4)) for _ in range(3)])
out,weights = attention(q,k,v)
other = F.scaled_dot_product_attention(*(torch.tensor(a) for a in (q,k,v)))
print('Tokens', example)
print('Attention weights:', np.round(weights, 3))
print('Max absolute NumPy/PyTorch error:', np.abs(out-other.numpy()).max())
print('Rows sum to:', weights.sum(-1))"""),
        md(r"""## Residual paths and layer normalization

A residual connection adds the input back after a transformation. In a post-normalized block, $Y=\mathrm{LayerNorm}(X+\mathrm{Attention}(X))$. A feed-forward block repeats the pattern. Layer normalization subtracts the per-position mean across hidden channels, divides by $\sqrt{\sigma^2+\epsilon}$, and applies learned scale and bias. The residual path lets a block refine an input while preserving a path for gradients. LayoutLM uses a bidirectional encoder. A decoder for autoregressive extraction would use a causal mask to generate output tokens, and could emit structured fields. A richer encoder or decoder would still need validation of the source evidence."""),
        md("""## Pretraining and transfer

A pretrained encoder learns representations using a large upstream corpus. A downstream head can then reuse them for candidate classification. Freezing disables encoder parameter updates. Here it also runs in evaluation and inference modes and caches candidate and label embeddings. Full fine-tuning would train encoder parameters along with the head and invalidate the cache at every update. It increases memory and overfitting risk, especially on a small synthetic dataset. A later bounded test can update only adapters or selected upper layers after checking family-held performance and rights for each artifact."""),
        code("""import json
from pathlib import Path

root = Path('reports/session09')
good = root/'diagnostic_validation.json'
ref = json.loads((root/'frozen_comparators.json').read_text())
audit = json.loads((root/'tokenizer_audit.json').read_text())
print('Official tokenizer:', audit['counts']['overall'])
for name,row in ref['methods'].items():
    m = row['document']['overall']
    print(name, 'macro F1:', round(row['document']['macro_value_f1'],4),
          'evidence-correct fields:', m['evidence_tp'])
if good.exists():
    import gzip
    import matplotlib.pyplot as plt

    results = json.loads(good.read_text())['methods']
    for name in ('neutral','layout','combined','layoutlm_hybrid'):
        row = results[name]['document']
        print(name,'macro F1:',round(row['macro_value_f1'],4),'evidence TP:',row['overall']['evidence_tp'])
    with gzip.open(root/'diagnostic_curves.json.gz','rt') as stream:
        curves = json.load(stream)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, curve in curves.items():
        points = [point for point in curve if point['accepted']]
        ax.plot([p['coverage'] for p in points], [p['risk'] for p in points], label=name)
    rules = results['rules']['document']['overall']
    ax.scatter(rules['coverage'], 1-rules['evidence']['precision'], color='black', label='rules')
    ax.set(xlabel='Coverage', ylabel='Evidence risk', xlim=(.25,1), ylim=(0,.5))
    ax.legend()
    fig.tight_layout()
    fig.savefig(root/'risk_coverage.png', dpi=150)
    plt.show()
else:
    print('Pretrained results unavailable. The reference table above is archived classical and MLP evidence.')"""),
        md(r"""## Practice and interview questions

1. With $Q=(1,0)$, $K_1=(1,0)$, $K_2=(0,1)$, $V_1=(2,0)$ and $V_2=(0,4)$, calculate the scaled scores, weights and output. Then mask key 2.
2. A candidate amount splits into three subwords, its matching OCR label into two. Explain how to pool the two spans and what to do if one subword of the amount is truncated.
3. For one position with hidden values $(1,3)$ and negligible $\epsilon$, calculate the normalized channels at unit scale and zero bias. Where does the residual get added in a post-normalized block?
4. Design a test that isolates coordinate embeddings from sequence order. Explain why a neutral-coordinate LayoutLM model still differs from an independently pretrained text encoder.
5. Explain how cached encodings avoid repeated compute in grouped CV and what must be recomputed when the encoder is fine-tuned.
6. A total is absent from OCR and the candidate export. Which metrics can a better embedding change on that page? Describe a separate experiment for a direct extraction model.

<details><summary>Check the arithmetic</summary>

1. Scores are $(1/\sqrt{2},0)$, weights approximately $(0.670,0.330)$, output about $(1.340,1.321)$. With the second key masked the output is $(2,0)$.
2. Average the amount and label subwords separately and concatenate. A partially truncated span gets a missing representation and indicator rather than a misleading partial mean.
3. Per-position mean is 2 and population variance is 1, so the channels become $(-1,1)$. Add the residual before layer normalization.

</details>"""),
    ], metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for i, cell in enumerate(notebook.cells):
        cell.id = f"session09-{i:02}"
    NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nb.write(notebook, Path("notebooks/09_transformers_document_intelligence.ipynb"))


if __name__ == "__main__":
    run()
