"""Build and run the tree models teaching notebook from published artifacts."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


def run():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    notebook = nb.v4.new_notebook(cells=[
        md(r"""# Session 7 · Trees, bagging and boosting

At a node, a decision tree tries thresholds such as a normalized gap to the nearest total label. It chooses the split that most reduces weighted child impurity. For positive fraction $p$, Gini is $1-p^2-(1-p)^2$, and entropy is $-p\log_2 p-(1-p)\log_2(1-p)$ with $0\log 0=0$. Information gain is parent entropy minus the sample-weighted child entropies. The recursion repeats independently on each child. A leaf scores a new candidate with its fitted positive fraction.

Depth limits the number of successive conditions. Minimum leaf size keeps very small groups from becoming leaves. Cost-complexity pruning chooses a subtree by minimizing $R(T)+\alpha|\mathrm{leaves}(T)|$. Pre-pruning limits growth first. A deeper tree can capture interactions such as small distance *and* monetary text; it can also memorize features of training families."""),
        code("""import gzip
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from operia.tree_numpy import fit, impurity, predict

path = Path('reports/session07')
features = json.loads(Path('reports/session05/transformer.json').read_text())['columns']
x = np.load('reports/session05/train_X.npz')['X']
y = np.load('reports/session05/train_y.npz')['y']
rows = np.flatnonzero(y >= 0)[:400]
cols = [features.index(k) for k in ('label_dy','digit_fraction','mean_confidence')]
toy = fit(x[rows][:, cols], y[rows], depth=3, min_leaf=15)
print('Root split:', features[cols[toy.column]], '<=', round(toy.threshold, 3), 'gain:', round(toy.gain, 4))
print('Training row y and score:', y[rows[0]], predict(toy, x[rows[:1]][:, cols])[0])
print('These are teaching fit scores.')"""),
        md(r"""## Bagging, Random Forest and Gradient Boosting

A bootstrap draws $n$ rows with replacement from $n$ available fit rows. One particular row is omitted with probability $(1-1/n)^n\approx e^{-1}$. Bagging averages independently fitted trees to reduce variance. Random Forest additionally samples features at each split to reduce correlation between trees. Folds still assign entire families together.

Boosting adds trees sequentially. For logistic loss with score $p$, the negative gradient is $y-p$. A small tree approximates this signal, then the ensemble updates the logit by a learning-rate-scaled increment. XGBoost uses gradients, Hessians and penalized leaf weights to score splits. HistGradientBoosting and XGBoost bin candidates' numeric features for efficient split search.

Bias is systematic underfit. Variance is sensitivity to the fit sample. Depth, leaf size, number of boosting rounds, shrinkage and regularization constrain flexibility. Bootstrap averaging can reduce variance without forcing each tree to be shallow. Compare fit and held-family AP rather than treating an increase on fitting rows as generalization."""),
        code("""grid = json.loads((path/'training_grid.json').read_text())
result = json.loads((path/'diagnostic_validation.json').read_text())['methods']
for name, selected in grid['chosen'].items():
    print(name, 'config', selected['config'], 'OOF macro F1', round(selected['policy']['value_f1'],4),
          'diagnostic macro F1', round(result[name]['document']['macro_value_f1'],4))
print('Nonlinear fallback selected within training:', grid['fallback'])"""),
        md("""## Risk, importance and explanations

Coverage counts all document-field slots. Risk is evidence error among returned answers. The diagnostic curve orders distinct values by score and reports prefixes. The hybrid starts with every fixed rule answer. Permutation importance measures the loss in AP and within-field Top-1 after scrambling a feature group. Correlated features can substitute for each other. Scrambling can also create combinations absent in real data. Internal split statistics reward opportunities to split and answer a different question.

SHAP attributes the change from an additive baseline to the features. TreeSHAP here explains the raw model logit. The baseline plus signed contributions should equal the logit. Use this to articulate why a score was high, even when the upstream OCR was wrong."""),
        code("""with gzip.open(path/'risk_coverage.json.gz', 'rt') as stream:
    curves = json.load(stream)
interpretation = json.loads((path/'interpretation.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(12,4.5))
for key in ('geometry','hybrid','xgboost_original','nonlinear_hybrid'):
    points = [r for r in curves[key] if r['accepted']]
    axes[0].plot([r['coverage'] for r in points], [r['risk'] for r in points], label=key)
o = result['rules']['document']['overall']
axes[0].scatter(o['coverage'], 1-o['evidence']['precision'], color='black', label='rules')
axes[0].set(xlabel='Coverage', ylabel='Evidence risk', xlim=(.25,1), ylim=(0,.45))
axes[0].legend()
importance = interpretation['permutation']['groups']
axes[1].barh(list(importance), [g['mean_drop'][1] for g in importance.values()])
axes[1].set(xlabel='Drop in conditional Top-1', title=interpretation['permutation_model'])
fig.tight_layout()
fig.savefig(path/'curves.png', dpi=150)
plt.show()
for r in interpretation['shap_examples']:
    print(r['metadata']['image_id'], r['metadata']['field'], r['metadata']['value'],
          'label:', r['supervised_label'], 'logit:', round(r['logit'],3), 'score:', round(r['score'],3))
    print([(s['feature'], round(s['contribution'],3)) for s in r['strongest'][:3]])"""),
        md(r"""## Practice away from the notebook

1. A total-candidate parent contains 4 positives and 8 negatives. An anchor-distance split sends 3 positives and 1 negative left. Compute Gini before the split, both child impurities, and the gain. Repeat using entropy. Would minimum leaf size 5 allow it?
2. For a fit bootstrap of size ten, compute the chance a specified candidate is omitted. Explain why a held-out family stays out of every bootstrap.
3. A boosting stage sees a positive candidate with score 0.30 and a negative with score 0.30. Give the negative logistic gradients and explain the direction of their logit updates.
4. The TreeSHAP explanation above sums in logit units. Pick the incorrect amount. Remove the largest contribution in your arithmetic and estimate the sigmoid score. Explain why that arithmetic does not predict the effect of physically changing a single OCR feature.
5. Compare Decision Tree depth settings by fit and held AP. Describe a pruning or leaf-size study that avoids selecting on diagnostic validation.

<details><summary>Answers for the calculations</summary>

1. Parent Gini ≈ 0.4444, left 0.375, right 0.21875, gain ≈ 0.1736. Entropies ≈ 0.9183, 0.8113 and 0.5436, gain ≈ 0.2855. The four-row left leaf violates minimum size 5.
2. $0.9^{10}\approx 0.3487$. Bootstrap is drawn only from fit rows after grouping.
3. $+0.70$ for the positive and $-0.30$ for the negative.

</details>

## Interview prompts

- Why can a Random Forest generalize better than one deeper tree?
- How do Gini and entropy differ from validation F1? Why choose a policy after estimating scores?
- Why might XGBoost improve global AP while conditional Top-1 hardly moves?
- Contrast permutation importance, mean decrease in impurity and TreeSHAP.
- When would you ship the logistic hybrid over a larger nonlinear model?
- What new evidence would justify a neural model when reachable candidate recall is already capped?"""),
    ], metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for i, cell in enumerate(notebook.cells):
        cell.id = f"session07-{i:02}"
    NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nb.write(notebook, Path("notebooks/07_tree_based_models.ipynb"))


if __name__ == "__main__":
    run()
