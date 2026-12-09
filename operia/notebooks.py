"""Create and execute the reproducible session notebooks."""
import sys
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

SESSIONS = {
    "01_invoice_eda": ("Invoice image quality", """
from collections import defaultdict
from statistics import mean
from operia.dataset import *
rows = generate('data/baseline', [(i, i % 3, 'baseline') for i in range(12)], ('clean', 'blur', 'low_contrast'))
groups = defaultdict(list)
for row in rows:
    groups[row['profile']].append(row)
summary = {p: {k: round(mean(r[k] for r in items), 3)
               for k in ('contrast', 'std', 'laplacian_variance')}
           for p, items in groups.items()}
write_json(Path('reports/image_quality.json'), summary)
summary
""", "Predict which profile reduces edge variance the most. Compare your prediction with the measured means."),
    "02_ocr_baseline": ("OCR preprocessing benchmark", "from operia.ocr import benchmark\nbenchmark()", "Predict which methods will help blurred text, then compare CER and WER by profile."),
    "03_field_extraction": ("Deterministic extraction", "from operia.extraction import benchmark\nbenchmark()", "Inspect an abstention and decide whether its cause is OCR, label matching, or layout."),
    "04_dataset_engineering": ("Family-disjoint dataset pilot", "from operia.pilot import run\nrun()", "Inspect rejected positives and explain which candidate features might improve recall without crossing split boundaries."),
}


def execute(key):
    title, code, exercise = SESSIONS[key]
    notebook = nb.v4.new_notebook(cells=[
        nb.v4.new_markdown_cell(f"# {title}"),
        nb.v4.new_code_cell(code.strip()),
        nb.v4.new_markdown_cell(f"## Active learning\n\n{exercise}"),
    ], metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    for index, cell in enumerate(notebook.cells):
        cell.id = f"{key[:2]}-{index}"
    NotebookClient(notebook, timeout=2400, resources={"metadata": {"path": str(Path.cwd())}}).execute()
    nb.write(notebook, Path("notebooks") / f"{key}.ipynb")


if __name__ == "__main__":
    for name in sys.argv[1:] or SESSIONS:
        execute(name)
