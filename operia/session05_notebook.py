"""Build and execute the session-five teaching notebook."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


def run():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    notebook = nb.v4.new_notebook(cells=[
        md(r"""# Session 5 · Feature engineering

Use the 500-image V2 pilot from `5f908f7`. The training export fits all feature statistics. Validation is descriptive here. Six reserved test families are untouched. Record a prediction before running each check and explain any unexpected result."""),
        code("""import json
from pathlib import Path
import numpy as np

from operia.features import NUMERIC, Transformer, export
from operia.model_protocol import grouped_folds

tables, pipeline, overview = export()
train = tables['train']
raw = train['raw']
y = np.load('reports/session05/train_y.npz')['y']
mask = y != -1
X = np.load('reports/session05/train_X.npz')['X']
print('Train X shape:', X.shape)
print('Validation rows:', len(tables['validation']['raw']))
print('Deterministic rule rejections retained:', overview['train']['counts']['overall']['rule_rejected'])"""),
        md(r"""## 1. Normalization and units

Use $x/W$ and $y/H$ to represent horizontal and vertical positions as proportions of page size. Neighbor distances divided by median glyph height $h$ are measured in glyph heights. If the page scales by $k$, then $kx/kW=x/W$. Signed displacements may be negative or exceed one glyph height.

**Exercise.** In training row 0, recover the left edge in pixels from its page-relative coordinate. Predict the normalized coordinate when both the page and box are doubled. Pick a candidate with a negative label gap and explain its sign."""),
        code("""from operia.dataset import SIZE
meta = train['metadata']
row0 = raw[0]
negative_index = next(i for i, r in enumerate(raw) if r['label_right_gap'] is not None and r['label_right_gap'] < 0)
print('Row 0:', meta[0]['image_id'], 'normalized left:', row0['left'], 'page width:', SIZE[0])
print('Negative-gap example:', meta[negative_index]['image_id'], raw[negative_index]['label_right_gap'])"""),
        md(r"""## 2. Standardization, missing data, and outliers

For a numerical feature with missing values, first fill using the training median $m$ and retain an indicator $I_mathrm{missing}$. Standardize with $z=(x-mu)/sigma$, where $mu$ and $sigma=sqrt{sum (x_i-mu)^2/n}$ are calculated after imputation, using labeled training rows. Constant columns use scale 1. A z-score is not bounded. The IQR rule flags values outside $[Q_1-1.5(Q_3-Q_1), Q_3+1.5(Q_3-Q_1)]$ for inspection. It does not delete them.

**Exercise.** Compute the standardized OCR mean confidence for row 0. Find a missing label gap and compute both its imputed z-score and its missing indicator. Explain why a one-edit label can count as an IQR outlier when most label edits are zero."""),
        code("""confidence = NUMERIC.index('mean_confidence')
gap = NUMERIC.index('label_right_gap')
missing_index = next(i for i, r in enumerate(raw) if r['label_right_gap'] is None)
print('Row 0 raw confidence, training mean, training scale:', raw[0]['mean_confidence'],
      pipeline.means[confidence], pipeline.scales[confidence])
print('Missing gap row and imputation inputs:', missing_index, pipeline.medians[gap],
      pipeline.means[gap], pipeline.scales[gap])
print('Confidence distribution:', overview['train']['numeric']['mean_confidence'])
print('Label-edit distribution:', overview['train']['numeric']['label_edits'])"""),
        md(r"""## 3. Correlation

Pearson correlation is $r=rac{sum_i(x_i-ar{x})(y_i-ar{y})}{sqrt{sum_i(x_i-ar{x})^2sum_i(y_i-ar{y})^2}}$. It measures linear association, using complete pairs here. With a binary target this is the point-biserial correlation. Candidate rows within a page are related, and a large correlation need not imply causation or independent predictive value.

**Exercise.** Predict the sign of the link between the candidate count for a field and its distinct value count. Calculate $r$ on labeled rows, then compare it with the link between candidate count and the target. Suggest a regularized or feature-drop comparison in training folds."""),
        code("""eligible = [r for r, keep in zip(raw, mask) if keep]
candidate_counts = np.array([r['field_candidate_count'] for r in eligible])
distinct_counts = np.array([r['field_distinct_values'] for r in eligible])
print('Sample (candidates, distinct, target):', list(zip(candidate_counts[:8], distinct_counts[:8], y[mask][:8])))"""),
        md(r"""## 4. Categorical encoding

For vocabulary $c_1,ldots,c_K$, encode category $c$ as $(mathbf{1}[c=c_1],ldots,mathbf{1}[c=c_K])$. There is a separate indicator for missing and for unseen values. Integer codes would impose distances with no semantic basis. Fields, recognized anchor labels and lexical format are categorical. Exact supplier names, invoice IDs and amount strings are excluded.

**Exercise.** Identify the active field indicator for row 0. For its anchor, predict which column activates if the OCR label is missing and which if it is unseen. Confirm that the two cases remain distinct."""),
        code("""field_names = [name for name in pipeline.columns if name.startswith('field=')]
print('Row 0 field and anchor:', row0['field'], row0['anchor_label'])
print('Ordered field columns:', field_names)"""),
        md(r"""## 5. Class imbalance and the training loss

Positive prevalence is $pi=n_+/(n_-+n_+)$. An always-negative classifier has accuracy $1-pi$ and zero positive recall. For a later logistic baseline, compare unweighted binary cross-entropy and weights $w_c=n/(2n_c)$ estimated inside each training fold. The indeterminate label is excluded from the loss. Candidate PR-AUC is useful, and document-level selection should also report what fraction of field instances had any positive candidate.

**Exercise.** Compute prevalence, always-negative accuracy and both class weights from the labeled training candidates. Explain why the indeterminate rows are separate. Check that every grouped fold holds out full families and discuss why splitting individual candidate rows would inflate performance."""),
        code("""labels, counts = np.unique(y, return_counts=True)
print('Counts by label:', dict(zip(labels.tolist(), counts.tolist())))
print('Grouped held-out candidate counts:', [len(held) for _, held in grouped_folds(meta)])"""),
        md("""## Check your work

Run the following cell after writing down your answers. Compare the numbers, then explain in your own words why candidate recall limits a field ranker."""),
        code("""p = row0['left'] * SIZE[0]
print(f'1. Left is {p:.1f} px. Doubling both leaves normalized left {2*p/(2*SIZE[0]):.4f}.')
print(f'2. Confidence z={X[0, confidence]:.4f}. Missing gap z={X[missing_index, gap]:.4f}, '
      f'indicator={X[missing_index, len(NUMERIC)+gap]:.0f}.')
print('3. Count vs. distinct:', np.corrcoef(candidate_counts, distinct_counts)[0,1].round(4),
      'count vs. target:', np.corrcoef(candidate_counts, y[mask])[0,1].round(4))
print('4. Active field:', next(k for k in field_names if X[0, pipeline.columns.index(k)]))
for label in (None, 'unseen anchor from an exercise'):
    arr = pipeline.transform([{**row0, 'anchor_label': label}])[0]
    print(label, next(k for k, value in zip(pipeline.columns, arr) if k.startswith('anchor_label=') and value))
positive = np.sum(y[mask] == 1)
negative = np.sum(y[mask] == 0)
n = positive + negative
print(f'5. Prevalence {positive/n:.2%}, always-negative accuracy {negative/n:.2%}, '
      f'w0={n/(2*negative):.3f}, w1={n/(2*positive):.3f}.')"""),
    ], metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for index, cell in enumerate(notebook.cells):
        cell.id = f"session05-{index:02}"
    NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nb.write(notebook, Path("notebooks/05_feature_engineering.ipynb"))


if __name__ == "__main__":
    run()
