"""Build and execute the advanced ranking lesson from published artifacts."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


def run():
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    notebook = nb.v4.new_notebook(cells=[
        md("""# Session 6.1 · Advanced features and ranking

The OCR, candidates and labels are frozen. Model choices use family-grouped training folds. Validation was already consulted during diagnosis, so its results are descriptive. Reserved test families are untouched."""),
        md(r"""## Global classification versus within-field ranking

Candidate AP sorts labeled spans across pages and fields. A large coefficient on candidate count can shift every competitor in the same group by almost the same amount, altering global AP while barely changing their ranking. Here we deduplicate normalized values by keeping the highest-scored representative, then measure evidence-aware Top-1 and Top-3 and the mean reciprocal rank $\mathrm{MRR}=\frac1N\sum_i 1/r_i$. We assign zero when no relevant representative is ranked and separately report metrics conditioned on a positive candidate existing."""),
        code("""import gzip
import json
from pathlib import Path
from pprint import pprint
import matplotlib.pyplot as plt

root = Path('reports/session06b')
historic = json.loads((root/'historical_audit.json').read_text())
results = json.loads((root/'diagnostic_validation.json').read_text())['methods']
print('Historic amount associations by target and source:')
pprint(historic['monetary_confusions']['logistic']['matrix'])
for name in ('original_logistic', 'geometry', 'interactions_no_arithmetic'):
    method = results[name]
    g = method['ranking']['overall']
    print(name, 'AP', round(method['candidate']['average_precision'],4),
          'Top-1', round(g['top1_accuracy'],4), 'Top-3', round(g['top3_accuracy'],4),
          'MRR', round(g['mrr'],4), 'conditional Top-1', round(g['top1_given_positive'],4))"""),
        md(r"""## Interactions and ablations

An interaction $\mathbf{1}[f=\mathrm{total}]\, d$ lets the slope for an anchor distance differ when the requested field is total. A linear score with the interaction can model this behavior without using a nonlinear estimator. An ablation removes or adds a named block under the same data, fold structure and selection criterion. Arithmetic features provide candidate-level support from distinct observed spans. They never make up an absent value or impose an order among the three amounts."""),
        code("""grid = json.loads((root/'training_grid.json').read_text())
for name, chosen in grid['chosen'].items():
    print(name, 'C=', chosen['c'], 'OOF macro F1=', round(chosen['policy']['value_f1'],4))
print('Hybrid chosen on training:', grid['hybrid'])"""),
        md("""## Risk and coverage

Coverage is the fraction of all field slots answered. Risk is one minus evidence precision among those answers. The curves use ranked prefixes, so equal-coverage and equal-precision comparisons are retrospective diagnostics. The hybrid curve starts by accepting every existing rule answer. Its frozen operating point uses the cutoff and margin selected in training."""),
        code("""with gzip.open(root/'diagnostic_curves.json.gz', 'rt') as stream:
    curves = json.load(stream)
fig, ax = plt.subplots(figsize=(8,4.8))
for name in ('original_logistic', 'geometry', 'interactions_no_arithmetic', 'hybrid'):
    points = [p for p in curves[name] if p['accepted']]
    ax.plot([p['coverage'] for p in points], [p['risk'] for p in points], label=name)
reference = results['rules']['document']['overall']
ax.scatter(reference['coverage'], 1-reference['evidence']['precision'], color='black', label='fixed rules')
ax.set(xlabel='Coverage over all fields', ylabel='Evidence risk', xlim=(.25, 1), ylim=(0,.5))
ax.legend()
fig.tight_layout()
fig.savefig(root/'risk_coverage.png', dpi=150)
plt.show()
print('Frozen hybrid additions:', results['hybrid']['changes'])"""),
        md("""## Independent practice

1. On a field with distinct normalized values scored 0.91, 0.86 and 0.80, only rank 2 has correct evidence. Compute Top-1, Top-3 and reciprocal rank. Add a second field with no positive candidate. Recompute the unconditional averages and the conditional averages.
2. Use the amount association counts above. Explain why tax can be ranked first for both subtotal and total despite high global AP. Name one feature that is constant across competitors and one that can change their order.
3. Suppose the shared distance slope is −0.4 and the total-specific interaction slope is −0.7. What is the distance slope for total and for subtotal before rescaling? Interpret a two-unit difference in distance. Explain why this interaction needs no reference annotation.
4. Compare the matched geometry/context models in the table with and without arithmetic and with interactions. Which pair isolates arithmetic at the same C? For each pair, explain what is held fixed and why the highest diagnostic validation run should not be used to retune.
5. Using the published hybrid additions, calculate the precision of the fallback alone. Compare it with the overall precision of the hybrid and explain which answers the fallback is allowed to change.

<details><summary>Answer check</summary>

1. Top-1 = 0, Top-3 = 1 and reciprocal rank = 0.5. With the missing-positive field, unconditional means are 0, 0.5 and 0.25. Conditional means remain 0, 1 and 0.5.
2. Candidate count is constant within a field and page. Distance to the target anchor relative to a competing label changes across competing boxes.
3. Total slope = −1.1, subtotal slope = −0.4. Two units lower logits by 2.2 and 0.8 respectively. The field and OCR boxes are available at inference.
4. Compare geometry_context with improved, and interactions_no_arithmetic with interactions, using the same C from training_grid.json. The folds, candidates, and tuning grid are held fixed. Validation was already used diagnostically.
5. Fallback precision = 118/126 = 93.65%, compared with 483/506 = 95.45% overall. It only answers rule abstentions.

</details>"""),
    ], metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for i, cell in enumerate(notebook.cells):
        cell.id = f"session06b-{i:02}"
    NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nb.write(notebook, Path("notebooks/06b_advanced_features_and_ranking.ipynb"))


if __name__ == "__main__":
    run()
