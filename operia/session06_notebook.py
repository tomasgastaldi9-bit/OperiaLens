"""Execute the session-six lesson using published experiment artifacts."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


def run():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    notebook = nb.v4.new_notebook(cells=[
        md(r"""# Session 6 · Logistic regression

A candidate is an OCR span proposed for a field. The binary target is $y=1$ when both normalized value and spatial evidence match. A wrong amount and the right amount beside the wrong label can both be negatives. An indeterminate candidate stays outside the binary loss. The unit of selection is a field on a document, so a later policy turns candidate scores into a value or an abstention."""),
        md(r"""## Logits and sigmoid

Combine transformed features linearly as $z=b+w^Tx$. A unit increase in feature $x_j$ changes log-odds by $w_j$ when all other coordinates are held fixed. The sigmoid $p=(1+e^{-z})^{-1}$ maps logits to scores in $(0,1)$. The fitted scores require calibration diagnostics before being interpreted as empirical probabilities. The value pool can contain several candidates for the same normalized amount."""),
        md(r"""## Loss, gradient, regularization

Binary cross-entropy is $ell=-ylog p-(1-y)log(1-p)$, equivalently $log(1+e^z)-yz$. The NumPy exercise computes the stable latter expression. Its derivative in $z$ is $p-y$. With a penalty $lambdalVert wVert_2^2/2$, the mean-loss gradients are $X^T(p-y)/n+lambda w$ and $operatorname{mean}(p-y)$ for the unpenalized intercept. Gradient descent subtracts the learning rate times the gradient. The experiment uses scikit-learn's L-BFGS optimizer. In that estimator, smaller $C$ strengthens regularization. Its exact objective scaling differs from the teaching implementation's $lambda$ convention.

The learned weights and intercept are **parameters**. $C$, class weighting, feature subset, and the score and margin cutoffs are **hyperparameters** chosen using grouped training predictions."""),
        code("""import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from operia.logistic_numpy import fit, sigmoid

root = Path('reports/session06')
feature_root = Path('reports/session05')
features = json.loads((feature_root/'transformer.json').read_text())['columns']
x = np.load(feature_root/'train_X.npz')['X']
y = np.load(feature_root/'train_y.npz')['y']
indices = np.flatnonzero(y >= 0)[:240]
cols = [features.index(n) for n in ['mean_confidence', 'field_candidate_count']]
toy_x, toy_y = x[indices][:, cols], y[indices]
w, b, history = fit(toy_x, toy_y)
print('Real training candidate sample:', toy_x[0], 'label:', toy_y[0])
print('Gradient-descent loss:', round(history[0], 4), '->', round(history[-1], 4))
print('Weights:', w, 'intercept:', round(b, 4))
plt.plot(history)
plt.xlabel('Gradient step')
plt.ylabel('Regularized loss')
plt.show()"""),
        md("""## Frozen validation and grouped learning curves

Candidate metrics use known labels only. The candidate confusion matrix uses a fixed score cutoff of 0.5. Field selection uses the different cutoff and margin selected out of fold. Reliability compares observed frequency to mean score within bins. The learning curve holds out whole training families and increases the number of other families available for fitting. Its full point pools 14 or 15 fit families. This is a diagnostic using the selected configuration and familiar training folds."""),
        code("""v = json.loads((root/'validation.json').read_text())
curve = v['candidate']['pr_curve']
bins = v['candidate']['calibration']
lc = json.loads((root/'learning_curve.json').read_text())
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].plot(curve['recall'], curve['precision'])
axes[0].set(xlabel='Recall', ylabel='Precision', title='Candidate precision–recall')
axes[1].plot([0,1], [0,1], '--', color='gray')
axes[1].scatter([r['mean_score'] for r in bins], [r['positive_rate'] for r in bins],
                s=[4*np.sqrt(r['count']) for r in bins])
axes[1].set(xlabel='Mean score', ylabel='Observed positive rate', title='Reliability by score bin')
for key, label in [('average_precision', 'Candidate AP'), ('macro_value_f1', 'Field macro F1')]:
    points = [np.array([r[key] for r in lc if (r['full'] if size == 15 else r['size'] == size)])
              for size in (4,8,12,15)]
    means = np.array([p.mean() for p in points])
    spread = np.array([p.std(ddof=1) for p in points])
    axes[2].errorbar(range(4), means, yerr=spread, marker='o', label=label)
axes[2].set(xticks=range(4), xticklabels=['4','8','12','14–15'], xlabel='Fit families', title='Grouped learning curve')
axes[2].legend()
fig.tight_layout()
fig.savefig(root/'curves.png', dpi=150)
plt.show()
print('Frozen choice:', v['config'])
print('Validation F1 by method:', {name: v[name]['macro_value_f1'] for name in ('deterministic','logistic')})"""),
        md(r"""## Independent practice

1. For standardized confidence $x_1=0.8$, candidate count $x_2=-1$, $w=(0.5,-0.7)$ and $b=-0.3$, compute the logit, sigmoid and both possible BCE values by hand.
2. For a single labeled positive with those features, compute the intercept gradient and the two coefficient gradients at $lambda=0.2$. Use a learning rate of $0.1$ to write the next intercept. State which parts came from the data and which from the penalty.
3. Candidate scores for one total are 0.82 and 0.81 for 100.00, and 0.78 for 101.00. Compute the chosen value at threshold 0.50 and margins 0.03 and 0.05. Explain what changes when the winning 100.00 candidate has the wrong box.
4. Inspect the first real candidate above. Hold its second feature fixed, add one training standard deviation to OCR confidence, and compute the change in odds under the toy model. Then choose a large coefficient in the experiment and explain why a correlated alternative feature can change its size.

## Interview prompts

- Derive the BCE gradient through the sigmoid. How would you verify it numerically?
- Why refit the feature transformer within each grouped fold? What leaks with a row-wise split?
- How can average precision improve while document-level F1 deteriorates?
- How do a threshold, a margin, and class weights change recall, abstention and calibration?
- Explain the difference between candidate recall, correct amount selection and correct evidence selection.
- A more flexible model raises fit scores but family-held scores stay flat. What experiments would distinguish a variance problem from an OCR ceiling?

<details><summary>Check the arithmetic after answering</summary>

1. The logit is 0.8. The score is about 0.690. BCE is about 0.371 for a positive and 1.171 for a negative.
2. The intercept gradient is about −0.310. The coefficient gradients are about −0.148 and +0.170. The next intercept is about −0.269.
3. Distinct scores are 0.82 and 0.78. Margin 0.03 selects 100.00. Margin 0.05 abstains. A wrong box can pass value accuracy and fail evidence accuracy.
4. The odds multiplier is $e^{w_1}$. Correlation lets weights trade off while producing similar scores.

</details>"""),
    ], metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for i, cell in enumerate(notebook.cells):
        cell.id = f"session06-{i:02}"
    NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nb.write(notebook, Path("notebooks/06_logistic_regression.ipynb"))


if __name__ == "__main__":
    run()
