from io import BytesIO

from PIL import Image, ImageDraw

from operia.external_header_benchmark import inside_region, reference_observed, references, sample, summarize
from operia.invoice_io import canonical_box
from operia.number_brazil_external_benchmark import rotated_jpeg


def test_tilted_jpeg_keeps_edge_evidence_and_projects_the_reference_box():
    source = Image.new("L", (760, 1075), 255)
    box = (14, 90, 34, 113)
    ImageDraw.Draw(source).rectangle(box, fill=0)
    truth = dict(id="edge", box=canonical_box(box, *source.size), access=[], other_number_boxes=[])

    for angle in (-3, 3):
        jpeg, rotated = rotated_jpeg(source, truth, angle)
        with Image.open(BytesIO(jpeg)) as decoded:
            bounds = decoded.point(lambda value: 255 if value < 127 else 0).getbbox()
            assert 0 < bounds[0] < bounds[2] < decoded.width
            assert 0 < bounds[1] < bounds[3] < decoded.height
            actual = canonical_box(bounds, *decoded.size)
            assert all(abs(a - b) <= 2 for a, b in zip(actual, rotated["box"], strict=True))


def test_fatura_sample_is_deterministic_and_template_balanced():
    names = [f"Template{i}_Instance{j}.jpg" for i in range(7) for j in range(200)]
    selection = sample(names)
    assert selection == sample(names[::-1])
    assert len(selection) == len(set(selection)) == 42
    assert all(sum(p.startswith(f"Template{i}_") for p in selection) == 6 for i in range(7))


def test_reference_distinguishes_issue_and_due_date_with_row_boxes():
    tokens = ["Date", "23-Sep-2026", "Due", "Date", "04-Oct-2026", "Invoice", "#", "00123"]
    tags = [3, 3, 4, 4, 4, 12, 12, 12]
    boxes = [[0, 0, 120, 10]]*2 + [[0, 20, 120, 30]]*3 + [[0, 40, 120, 50]]*3
    expected = references(tokens, tags, boxes, 595, 841)
    assert expected["date"][0] == "2026-09-23"
    assert expected["due_date"][0] == "2026-10-04"
    assert expected["invoice_number"][0] == "00123"
    assert inside_region(expected["date"][1], expected["date"][1])
    assert not inside_region(expected["due_date"][1], expected["date"][1])


def test_metrics_separate_regressions_from_unannotated_outputs():
    region = [0, 0, 100, 10]
    value = [60, 1, 80, 9]
    results = [{"fields": {
        "invoice_number": {"expected": (None, None), "base": (None, None), "policy": ("01", value)},
        "date": {"expected": ("2026-09-23", region),
                 "base": ("2026-09-23", value), "policy": ("2026-10-04", value)},
    }}]
    totals = summarize(results)
    assert totals["invoice_number"]["policy_unannotated_predictions"] == 1
    assert totals["invoice_number"]["new_wrong"] == 0
    assert totals["date"]["base_localized"] == totals["date"]["correct_lost"] == totals["date"]["new_wrong"] == 1


def test_ocr_witness_must_be_in_the_annotated_row():
    box = [10, 40, 70, 50]
    tokens = [{"text": "23-Sep-2026", "box": box, "image_box": box}]
    assert reference_observed("date", "2026-09-23", [0, 40, 100, 55], tokens)
    assert not reference_observed("date", "2026-09-23", [0, 0, 100, 20], tokens)
