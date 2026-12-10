"""Execute the deep-learning lesson against the frozen CPU experiment."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


def run():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    notebook = nb.v4.new_notebook(cells=[
        md(r"""# Session 8 · CPU deep learning and within-field ranking

A tensor stores an array with a shape and data type. Here $X\in\mathbb R^{B\times D}$ contains $B$ candidates and $D$ transformed features. A dense layer computes $XW+b$, broadcasting one bias vector across the batch. A perceptron combines features into a single linear threshold. An MLP stacks dense layers with nonlinear activations, allowing combinations of geometry, field and text shape to affect scores. ReLU is $\max(0,z)$; sigmoid $1/(1+e^{-z})$ maps a real logit to a score in $(0,1)$. We keep raw output logits for stable training.

Forward propagation evaluates layers in order, $A=XW_1+b_1$, $H=\operatorname{ReLU}(A)$, $z=HW_2+b_2$. The mean binary loss is $\operatorname{mean}(\log(1+e^z)-yz)$. By the chain rule, $g=(\sigma(z)-y)/B$, $\nabla_{W_2}=H^\top g$, and $\nabla_{W_1}=X^\top[(gW_2^\top)\odot\mathbf 1[A>0]]$. Backpropagation propagates these derivatives from the loss toward earlier parameters. Autograd builds and differentiates the graph during forward/backward computation."""),
        code("""import json
import gzip
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from operia.mlp_numpy import initialize, check_gradients, fit, loss_and_gradient

source = Path('reports/session05')
root = Path('reports/session08')
names = json.loads((source/'transformer.json').read_text())['columns']
matrix = np.load(source/'train_X.npz')['X']
labels = np.load(source/'train_y.npz')['y']
idx = np.flatnonzero(labels >= 0)[:120]
columns = [names.index(c) for c in ['label_dy', 'digit_fraction', 'mean_confidence']]
x, y = matrix[idx][:, columns].astype(float), labels[idx].astype(float)
p = initialize(x.shape[1])
print('Batch, first-layer weights:', x.shape, p['w1'].shape)
print('Central-difference max error:', check_gradients(x[:15], y[:15], p))
t = {k: torch.tensor(v, requires_grad=True) for k,v in p.items()}
logits = torch.relu(torch.tensor(x) @ t['w1'] + t['b1']) @ t['w2'] + t['b2']
torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor(y)).backward()
_, manual = loss_and_gradient(x, y, p)
print('Autograd max error:', {k: np.max(np.abs(t[k].grad.numpy()-manual[k])).item() for k in p})
_, history = fit(x, y)
print('Educational fit loss:', history[0], '->', history[-1])"""),
        md(r"""## Optimization and regularization

Full-batch descent updates $w\leftarrow w-\eta \nabla L$ using the full fit set. SGD estimates the gradient from a batch; Adam uses moving averages of gradients and squared gradients to adapt the update scale. AdamW applies weight decay separately from that adaptive gradient. The learning rate $\eta$ sets step size, batch size sets the number of sampled candidates or groups per step, and an epoch is a pass over the fit examples or groups.

Hidden weights use He initialization (variance approximately $2/\mathrm{fan\_in}$) to preserve signal scale with ReLU. Dropout randomly zeros hidden activations during fitting, with inverted scaling of the activations that remain. It is disabled during scoring. Weight decay shrinks weights; early stopping limits the number of epochs based on loss on inner held families. The external fold remains unseen until scoring. Refit the complete outer training partition for the chosen epoch count."""),
        md(r"""## Pointwise and pairwise objectives

BCE asks if a candidate has both the correct normalized value and evidence. Pairwise loss asks whether the positive logit is greater than a known negative logit in the same document and field:
$\ell_{\mathrm{pair}}=\log(1+e^{z_- - z_+})$.
Adding a constant to both logits leaves this loss unchanged. Pairwise loss therefore need not learn that a field is unreachable or that one document's score is comparable to another's. We give each eligible group equal weight, retain all its known positive/negative pairs and never treat unknown or other positives as negatives. For threshold comparisons, pairwise scores apply a sigmoid after centering logits by the labeled fit mean. This fixes an arbitrary shift and provides no calibration guarantee."""),
        code("""train = {obj: json.loads((root/f'{obj}_training.json').read_text()) for obj in ('bce','pairwise')}
model_summary = json.loads((root/'models.json').read_text())
for objective, data in train.items():
    selected = model_summary['policies'][objective]
    print(objective, selected)
    for row in data['runs']:
        print(row['index'], 'OOF F1', round(row['policy']['value_f1'],4),
              'AP', round(row['candidate']['average_precision'],4),
              'conditional Top-1', round(row['ranking']['overall']['top1_given_positive'],4))"""),
        code("""with gzip.open(root/'diagnostic_curves.json.gz','rt') as f:
    curves = json.load(f)
fig, axes = plt.subplots(1, 3, figsize=(15,4.2))
for ax, objective in zip(axes[:2], ('bce','pairwise')):
    chosen = model_summary['policies'][objective]['solo']
    first = train[objective]['runs'][chosen]['folds'][0]['stopping']
    trace = first['history']
    for label,key in [('inner fit','fit'),('inner stop','inner_stop')]:
        ax.plot([row['epoch'] for row in trace], [row[key] for row in trace], label=label)
    ax.axvline(first['chosen_epoch'], color='gray', linestyle='--', label='chosen epoch')
    ax.set(title=objective+' fold 0', xlabel='Epoch', ylabel='Objective')
    ax.legend()
for name in ('hybrid','nonlinear_hybrid','bce_standalone','bce_hybrid','pairwise_standalone'):
    points = [p for p in curves[name] if p['accepted']]
    axes[2].plot([p['coverage'] for p in points], [p['risk'] for p in points], label=name)
axes[2].set(xlabel='Coverage', ylabel='Evidence risk', xlim=(.45,1), ylim=(0,.5))
axes[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig(root/'curves.png', dpi=150)
plt.show()"""),
        md(r"""## Independent practice

1. A batch of 256 candidates has 143 features. Give the shapes of $X$, $W_1$, $H$ and $W_2$ for hidden width 32. Include biases to compute the number of learned parameters.
2. With positive logit 1.2 and negative logit 0.7, compute pairwise loss. Repeat with both logits raised by 2. Why do pointwise losses change?
3. A tax group has two positives, three negatives and one indeterminate candidate. Count the eligible pairs. Explain why a group with five known negatives and zero positives provides no pairwise training signal, even though it provides BCE signal.
4. Take the first unit in the NumPy demo. Derive the gradient at a negative preactivation and explain why a finite difference near zero can disagree with the selected subgradient.
5. Select the best epoch from the displayed stopping trace using a 0.0001 minimum delta and five epochs of patience. Explain why it would be leakage to select that epoch on the outer fold.

<details><summary>Check the calculations</summary>

1. $X:256\times143$, $W_1:143\times32$, $H:256\times32$, $W_2:32\times1$. There are 4,641 parameters including biases.
2. $\log(1+e^{-0.5})\approx0.474$ in both cases. BCE uses individual logits relative to zero.
3. Six eligible pairs. No positive-negative comparison exists in an all-negative group.
4. ReLU has zero derivative at strictly negative input. At its kink the derivative is not unique.

</details>

## Interview prompts

- Compare SGD and AdamW. What changes when you halve the learning rate?
- Why initialize ReLU layers with He variance? Why do identical initialization vectors cause a symmetry problem?
- What can Autograd verify and what does it assume about the forward graph?
- Why can pairwise and pointwise models have similar conditional Top-1 but different global AP and abstention behavior?
- What information can a document Transformer use that this candidate MLP never sees?"""),
    ], metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for i, cell in enumerate(notebook.cells):
        cell.id = f"session08-{i:02}"
    NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nb.write(notebook, Path("notebooks/08_deep_learning_pytorch.ipynb"))


if __name__ == "__main__":
    run()
