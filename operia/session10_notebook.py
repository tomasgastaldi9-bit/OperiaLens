"""Build and execute the multimodal document extraction lesson."""
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient


def run():
    md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
    notebook=nb.v4.new_notebook(cells=[
        md(r"""# Session 10 · Multimodal extraction and candidate recovery

A vision encoder reads pixels. A patch embedding flattens a $p\times p\times C$ tile and projects it to a learned vector. Those vectors retain visual patterns such as strokes and neighboring cells; positions convey where patches came from. Resizing can weaken a comma or digit before encoding. A vision-language model combines image representations with token embeddings so a decoder can generate text conditioned on the invoice and the requested schema.

An autoregressive decoder estimates $P(y\mid I,s)=\prod_t P(y_t\mid y_{<t}, I,s)$. It can output JSON but the probabilities optimize likely text, and schema and source fidelity still require checks. Zero-shot inference here means using an existing checkpoint with an image and task instruction and no task-specific updates or demonstrations. The model saw neither our OCR text nor the reference invoice record."""),
        md("""## Hallucination and grounding

A wrong output may be an OCR-like transcription error, a field swap, or an unsupported value. Distinguish these when the evidence permits it. A number copied exactly can still be attached to the wrong label. Here grounding requires a valid localized region for that field. PaddleOCR returns word boxes that we compare to the rendered evidence. SmolVLM emits values only, so even a correct text value does not qualify as a localized candidate. The parser checks one strict JSON object, seven exact keys, and field-level normalization. It refuses duplicate keys and never fills from arithmetic."""),
        code("""import json
from pathlib import Path
from IPython.display import Image, display
root = Path('reports/session10')
old = json.loads((root/'baseline_misses.json').read_text())
print('Frozen JPEG validation diagnoses:',old['counts']['validation/jpeg_low_resolution'])
display(Image(filename=root/'baseline_visual_audit.png',width=850))"""),
        code("""d = json.loads((root/'comparison.json').read_text())
for name, method in d['paddle']['methods'].items():
    r=method['validation']
    print(name, 'pages', r['pages'],'candidate recall',round(r['candidate_recall'],4),
          'grounded micro F1',round(r['evidence']['f1'],4),
          'value macro F1',round(r['macro_value_f1'],4),'abstentions',r['abstentions'])
print('Training-selected Paddle fallback:',d['paddle']['fallback'])
print('SmolVLM format:',d['vlm']['format_counts'])
if (root/'recovered_visual_audit.png').exists():
    display(Image(filename=root/'recovered_visual_audit.png',width=850))"""),
        md(r"""## Work through the numbers

1. Resize a 760×510 invoice to 768×512, use patch size 16 and RGB. Calculate the number of patches and the dimension before projection. How many patches remain if a later pixel shuffle merges each $2\times2$ block?
2. The primary OCR reaches 497 of 685 fields. If a secondary OCR introduces 20 new grounded positives and 13 wrong proposals, calculate oracle candidate recall. Explain what extra information is needed to compute realized precision.
3. The decoder assigns 0.8, 0.5 and 0.25 to three consecutive generated tokens. Compute their joint conditional probability. Why can the token sequence still violate the required schema?
4. Pick a recovered field from the sheet. Write down the value and the visible label before reading the result. Explain whether the box proves the value belongs to that field.
5. A model emits the correct total without a box and an incorrect tax on a box belonging to subtotal. Give the value and evidence scores for both and describe a conservative fallback.
6. Compare native versus row-ordered OCR error rates. How can a model improve recognition yet emit a worse reading order?

<details><summary>Check the calculations</summary>

1. $48\times32=1,536$ patches, each with $16\times16\times3=768$ inputs. A two-by-two grouping gives 384 tokens.
2. Oracle recall is $517/685\approx75.47\%$. Selection policy and which erroneous proposals are accepted determine realized precision.
3. $0.8\cdot0.5\cdot0.25=0.10$. Probability of tokens does not imply structural validity.
5. Total gets value credit only. Tax gets neither. A fallback can abstain until a verified location supports the extracted field.

</details>

## Interview prompts

- Contrast OCR plus candidate generation with image-to-JSON generation when the source text is missed.
- Why can engine confidence values have different meanings? What would you need before combining them?
- How would you stratify visual legibility tests and measure annotation agreement on low-resolution evidence?
- How would you validate a multimodal model's grounding claims without letting reference boxes enter inference?
- Why do deduplication and preserving provenance matter in the union of two OCR engines?"""),
    ],metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})
    for i,cell in enumerate(notebook.cells):
        cell.id=f"session10-{i:02}"
    NotebookClient(notebook,timeout=120,resources={"metadata":{"path":str(Path.cwd())}}).execute()
    nb.write(notebook,Path("notebooks/10_multimodal_document_extraction.ipynb"))


if __name__=="__main__":
    run()
