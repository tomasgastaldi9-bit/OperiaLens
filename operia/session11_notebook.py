"""Build the executed grouped-generalization teaching notebook."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


def run():
    md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
    notebook=nb.v4.new_notebook(cells=[
        md(r"""# Session 11 · Dataset scaling and independent synthetic evaluation

A clean original and its five views share values, geometry and much of their visual signal. Splitting by page would let near replicas enter both training and evaluation. Grouping by family prevents shared template IDs as well as shared originals. The reserved families were generated only after the model and policy seal was present on GitHub. All 5,000 images were generated. The CPU OCR experiment evaluates a prespecified family-stratified subset.

Within-family generalization means learning new values or degradations of a familiar layout. Family-held generalization means transferring to new structural templates. Both this training and test were drawn from one synthetic generator. Invoices from new organizations and scanning devices can shift layout frequencies, OCR quality, field formats and missingness."""),
        code("""import json
from pathlib import Path
import matplotlib.pyplot as plt

p = Path('reports/session11')
audit = json.loads((p/'dataset_audit.json').read_text())
seal = json.loads((p/'test_open.json').read_text())
print('Verified seal:',seal['verified_seal'])
print('Generated:',{k:(r['originals'],r['images']) for k,r in audit['splits'].items()})
print('Split comparisons:',audit['comparisons'])"""),
        md("""## Separate quantity from diversity

Doubling from two to four originals per family holds family identity fixed at a given curve point. Compare 6×4 with 12×2 at equal total originals to examine diversity. This is one fixed nested ordering, so particular family choices still matter. Every plotted fit is fitted only on training and scored on the same development cohort with one threshold policy."""),
        code("""curves = json.loads((p/'learning_curves.json').read_text())
fig, ax = plt.subplots(figsize=(7,4))
for count in (6,12,18):
    rows = [r for r in curves if len(r['families'])==count]
    ax.plot([r['originals'] for r in rows],[r['macro_evidence_f1'] for r in rows],
            marker='o',label=f'{count} families')
ax.set(xlabel='Training originals',ylabel='Validation macro evidence F1')
ax.legend()
fig.tight_layout()
fig.savefig(p/'learning_curves.png',dpi=150)
plt.show()
test = json.loads((p/'evaluation_test.json').read_text())
for method, rows in test['methods'].items():
    r = rows['test']
    print(method,'macro F1',round(r['macro_evidence_f1'],4),'micro F1',round(r['evidence']['f1'],4),
          'correct evidence',r['evidence_tp'],'exact invoices',r['exact_evidence'])
for name,b in test['intervals'].items():
    print(name,b)"""),
        md(r"""## Paired uncertainty and distribution shift

For each image, compute the two systems' contributions to true positives, predictions and expected values. Aggregate those contributions inside each original or family. Sample clusters with replacement, keeping both systems paired, and recompute $F_1=2TP/(N_{pred}+N_{expected})$. Use the 2.5th and 97.5th percentiles of the sampled differences. Resampling individual candidate rows would ignore shared layout and degradation dependence. A six-family bootstrap has few independent clusters and unstable tails. Resampling originals ignores between-family uncertainty. Compare both intervals as sensitivity analyses.

**Exercises**

1. Explain why a 200-original test dataset can yield 24 original clusters in a particular reported metric. Which denominator belongs in field recall? Which clusters belong in the paired Paddle comparison?
2. Find the two curve points that hold original count constant and compare six and twelve families. Compute the change. Then hold family count constant and double originals per family. What confounding remains?
3. Two families contribute (TP, predictions, expected) of (5, 8, 10) and (12, 15, 20). Compute pooled F1. Draw families (2, 2) and calculate the bootstrap F1. Explain why the arithmetic mean of family F1 scores is a different metric.
4. Describe how supplier, family, image and content fingerprints can find different leakage modes. How would you check a pair flagged by an image hash?
5. If a future production cohort contains more low-resolution JPEG than the synthetic test, explain why an overall metric can shift without a model update. Propose a reporting stratification.
6. A shadow engine raises the candidate ceiling but fails the precision gate. Explain what changes in the data available to a future ranker and what remains true of current extraction decisions.

<details><summary>Check the arithmetic</summary>

3. Pooled F1 is $34/53\approx0.6415$. Drawing family 2 twice gives $48/70\approx0.6857$.

</details>

## Interview prompts

- When should a grouped test be opened and how can Git prove its order?
- Why can a candidate ceiling improve while invoice-level exactness falls?
- How do repeated variants alter your bootstrap unit and your sampling design?
- Which aspects of a synthetic test remain weak evidence for deployment on real invoices?"""),
    ],metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})
    for i,cell in enumerate(notebook.cells):
        cell.id=f"session11-{i:02}"
    NotebookClient(notebook,timeout=120,resources={"metadata":{"path":str(Path.cwd())}}).execute()
    nb.write(notebook,Path("notebooks/11_dataset_scaling_and_generalization.ipynb"))


if __name__=="__main__":
    run()
