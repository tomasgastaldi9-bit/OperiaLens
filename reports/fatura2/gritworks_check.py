"""Independent GritWorks check with one invoice in two capture conditions."""
import hashlib
import json
from urllib.request import urlopen

from operia.external_header_benchmark import compare_headers
from operia.invoice_inference import inference
from operia.invoice_io import canonical_box, route
from operia.pilot import overlap
from operia.public_invoice_benchmark import reference_date

REVISION = "681dfc3fecbd9c77eb470f63d9c9e4b9dc1a862e"
REPOSITORY = "https://huggingface.co/datasets/Gritworks/synthetic-invoice-po-ocr-sample"
SAMPLES = {
    "goods_invoice_clean": (
        "9c82f87218909ad92ca18dddda0b3cae8bb3bc3d6fe681668f74b0f6663cba86",
        "0102cfc6feb38f3c2bde93f05104d4712204e9e3e2c461fe21b841fc7eac707a",
    ),
    "goods_invoice__blur": (
        "57c082cecfb55bd1371723c6a8bdc864046c48c21ec8fc816bef9a9bb8a550d8",
        "080bd9b2421d2b798abebc74822844c044417fa26363eed2a403f0e2df8d228e",
    ),
}


def fetch(path, checksum):
    with urlopen(f"{REPOSITORY}/resolve/{REVISION}/{path}", timeout=60) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError(f"GritWorks hash mismatch for {path}")
    return payload


def run():
    output = {}
    for sample, (pdf_hash, label_hash) in SAMPLES.items():
        pdf = fetch(f"pdf/{sample}.pdf", pdf_hash)
        labels = json.loads(fetch(f"ground_truth/{sample}.boxes.json", label_hash))
        expected = {f["key"]: f for f in labels["fields"]}
        result = inference(pdf, mode="ocr", inspect_text=False)
        doc = route(pdf, mode="ocr", inspect_text=False)
        assert result["route"] == doc["engine"] == "tesseract"
        width, height = labels["page_sizes_pt"][0]
        number = expected["document_number"]
        box = canonical_box(number["bbox"], width, height)
        date = reference_date(expected["document_date"]["value"])
        if date is not None:
            raise ValueError("Expected an ambiguous issue date in this fixed sample")
        output[sample] = {
            "pdf_sha256": pdf_hash, "labels_sha256": label_hash, "date_reference": "ambiguous",
            "policies": {
                policy: {
                    "number_correct": values["invoice_number"][0] == number["value"],
                    "number_localized": values["invoice_number"][0] == number["value"]
                    and overlap(values["invoice_number"][1], box),
                    "number_abstained": values["invoice_number"][0] is None,
                    "date_abstained": values["date"][0] is None,
                }
                for policy, values in zip(
                    ("base", "policy", "adapted"), compare_headers(result, doc["tokens"]), strict=True
                )
            },
        }
    return dict(revision=REVISION, distinct_invoices=1, samples=output)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
