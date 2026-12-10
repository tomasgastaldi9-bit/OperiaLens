"""Build and execute the fine-tuning and PEFT lesson."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


def run():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    notebook = nb.v4.new_notebook(cells=[
        md("""# Session 9.1 · Fine-tuning and parameter-efficient transfer

LayoutLM saw documents in pretraining. Transfer learning reuses that starting point for a new task, here deciding whether OCR evidence supports a candidate invoice field. In feature extraction, only the classifier learns. In last-layer fine-tuning, the final encoder block and the classifier learn. Freezing sets encoder parameters outside the optimizer and disables their gradient tracking. If a frozen operation sits downstream of a trainable one, gradients can still pass through that operation to the trainable input.

Catastrophic forgetting is loss of upstream capabilities during adaptation, especially with narrow data or large updates. This pilot measures extraction, not retention on upstream tasks. A frozen base or a removable adapter preserves access to the original checkpoint; the adapted output can still drift. PEFT changes a small parameter subset. A bottleneck adapter adds a trainable down-projection, activation and up-projection on a residual path. LoRA instead adds a low-rank weight update."""),
        md(r"""## LoRA algebra

For $W_0\in\mathbb R^{d_{out}\times d_{in}}$, choose rank $r$ and train $A\in\mathbb R^{r\times d_{in}}$, $B\in\mathbb R^{d_{out}\times r}$. The update is $\Delta W=(\alpha/r)BA$. With row-batched inputs, the adapter computes $(XA^T)B^T$. The update has rank at most $r$ and uses $r(d_{in}+d_{out})$ trainable numbers. Alpha sets branch scale; dropout regularizes inputs to that branch during training. Zero $B$ preserves the original function at initialization. At that step $A$ gets a zero gradient and $B$ can learn; $A$ gets signal after $B$ moves. During evaluation the update can be merged into the frozen weight for equivalent linear outputs. The experiment adapts Query and Value in the final layer only."""),
        code("""import torch
from torch import nn
from operia.lora import LoRALinear
torch.manual_seed(91)
base = nn.Linear(6,5)
layer = LoRALinear(base,rank=2,alpha=4,dropout=.1)
x = torch.randn(4,6)
print('A/B/output shapes:',layer.a.shape,layer.b.shape,layer(x).shape)
print('Trainable entries:',sum(p.numel() for p in layer.parameters() if p.requires_grad))
torch.testing.assert_close(layer(x),base(x))
layer(x).square().mean().backward()
print('First gradient norms A/B:',layer.a.grad.norm().item(),layer.b.grad.norm().item())
with torch.no_grad():
    layer.b.add_(layer.b.grad,alpha=-.01)
layer.eval()
torch.testing.assert_close(layer(x),nn.functional.linear(x,layer.effective_weight(),base.bias))
print('Merged and unmerged eval agree')"""),
        md("""## Training memory and control

Inference holds weights, inputs and transient activations. Training additionally holds activations needed for backward, gradients, and optimizer state. AdamW normally stores two moments per trained weight. With float32, parameters, gradients and both moments alone cost roughly 16 bytes per trainable value, before activations and framework overhead. Small LoRA parameter files do not imply tiny working memory: the frozen base must still execute. The measured experiment uses real forwards and backwards over whole OCR pages and only stores token/alignment plans between passes.

The matched manual-only logistic control uses the exact manual columns from the archived combined LayoutLM model. The grids, transformations and grouped selection are identical. The separate three-way neural adaptation experiment uses the same smaller page budget and head for all modes. Compare its modes with one another before comparing absolute scores with a full-data historical logistic model."""),
        code("""import json
from pathlib import Path
import matplotlib.pyplot as plt
from operia.peft_experiment import MODES

root = Path('reports/session09b')
control = json.loads((root/'manual_control.json').read_text())
runs = {mode:json.loads((root/f'{mode}.json').read_text()) for mode in MODES}
smoke = {mode:json.loads((root/f'{mode}_smoke.json').read_text()) for mode in MODES}
print('Matched OOF:',control['paired_oof'])
for name,r in runs.items():
    d=r['diagnostic']['document']
    print(name,'OOF F1',round(r['policy']['value_f1'],4),
          'diagnostic F1',round(d['macro_value_f1'],4),
          'evidence TP',d['overall']['evidence_tp'],'trainable',r['params']['trained'])
fig, axes = plt.subplots(1,2,figsize=(11,4))
families=control['per_family']
axes[0].bar([r['family'] for r in families],[r['combined']['macro_f1']-r['manual']['macro_f1'] for r in families])
axes[0].axhline(0,color='black',linewidth=.7)
axes[0].set(xlabel='Held training family',ylabel='Combined minus manual macro F1')
axes[1].bar(list(runs),[smoke[k]['peak_rss_mib'] for k in runs])
axes[1].set(ylabel='Smoke peak process RSS (MiB)',title='Same CPU budget')
fig.tight_layout()
fig.savefig(root/'comparison.png',dpi=150)
plt.show()"""),
        md(r"""## Exercises and interview questions

1. For $d_{in}=d_{out}=768$ and $r=4$, calculate the dimensions of $A,B,BA$ and the trainable count for Query and Value in one layer. Repeat for rank 8.
2. For rank 4 and alpha 8, calculate the multiplier. What happens if rank doubles at fixed alpha? Which part does dropout act on?
3. Given roughly 7.09M trainable float32 values for the final-layer model and 13,834 for LoRA with its head, approximate the memory for gradients and both AdamW moments. Explain why the observed process peak does not shrink by that ratio.
4. Find a training family where embeddings hurt in the matched control. Explain why a tiny pooled OOF gain does not establish a gain on independent data.
5. If Query and Value B matrices are zero at initialization, derive the first gradient for A using the chain rule. Why does this not imply a dead branch?
6. In an interview, distinguish a frozen encoder, an adapter, a LoRA update and full fine-tuning. How would you detect forgetting separately from extraction quality? Why must a forward and backward actually run during training?

<details><summary>Check the calculations</summary>

1. $A:4\times768$, $B:768\times4$, $BA:768\times768$. Each projection adds 6,144 values and both add 12,288. Rank 8 doubles those counts.
2. Scale 2 at rank 4 and 1 at rank 8. The adapter sees dropout on its input; the frozen linear path is unchanged.
3. Gradients and two moments cost about 12 bytes per trainable entry, roughly 85 MB versus 166 kB. Both modes still need the frozen checkpoint and activation tensors.
5. The derivative with respect to A contains a factor of B, so it is zero when B is zero. The derivative with respect to B contains the nonzero output of A, so B can move first.

</details>"""),
    ], metadata={"kernelspec": {"name":"python3","display_name":"Python 3","language":"python"}})
    for i,cell in enumerate(notebook.cells):
        cell.id = f"session09b-{i:02}"
    NotebookClient(notebook,timeout=120,resources={"metadata":{"path":str(Path.cwd())}}).execute()
    nb.write(notebook,Path("notebooks/09b_fine_tuning_and_peft.ipynb"))


if __name__ == "__main__":
    run()
