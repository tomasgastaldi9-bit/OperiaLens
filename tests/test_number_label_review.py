from PIL import Image, ImageDraw

from operia.number_label_review import CHECK_EDGE, LABEL_FOUND, number_label_reason


def word(text, x0, x1, *, top=40, confidence=95):
    box = [x0, top, x1, top + 15]
    return dict(text=text, box=box, image_box=box, confidence=confidence)


def test_requires_one_reliable_invoice_label_and_avoids_purchase_order():
    raster = Image.new("L", (760, 510), 255)
    label = word("Invoice number:", 80, 215)
    assert number_label_reason([label], raster) == LABEL_FOUND
    assert number_label_reason([label, word("Invoice ID", 80, 215, top=70)], raster) is None
    assert number_label_reason([label, word("PO-101", 250, 300)], raster) is None
    assert number_label_reason([word("Invoice number:", 80, 215, confidence=42)], raster) is None


def test_edge_reason_requires_label_or_ink_at_the_boundary():
    raster = Image.new("L", (760, 510), 255)
    label = word("Invoice number:", 80, 215)
    fragment = word("123", 728, 759)
    assert number_label_reason([label, fragment], raster) == LABEL_FOUND
    ImageDraw.Draw(raster).line((759, 42, 759, 50), fill=0)
    assert number_label_reason([label, fragment], raster) == CHECK_EDGE
    assert number_label_reason([word("Invoice number:", 610, 757)], raster) == CHECK_EDGE
