from PIL import Image

from operia.number_word_confirmation import compare_confirmation, matching_word


def word(text, box=(30, 15, 120, 42)):
    return dict(text=text, box=box)


def test_requires_one_complete_identifier_after_an_invoice_label():
    identifier = word("INV-008")
    assert matching_word([word("Invoice"), word("No."), identifier], "INV-008") is identifier
    for tokens in (
        [word("PO"), identifier],
        [word("Purchase"), word("Order"), identifier],
        [word("INV-0088")],
        [word("No."), word("008"), identifier],
        [identifier, word("PO-007")],
    ):
        assert matching_word(tokens, "INV-008") is None


def test_confirmation_projects_just_the_number_to_the_page():
    raster = Image.new("L", (760, 510), 255)
    candidate = dict(value="INV-008", box=[100, 100, 200, 120])
    line, result = compare_confirmation(raster, candidate, read=lambda _: {
        "text": "No. INV-008", "tokens": [word("No."), word("INV-008", (90, 21, 210, 69))],
    })
    assert line is None
    assert result == dict(value="INV-008", box=[123, 100, 163, 116])


def test_confirmation_rejects_words_in_padding():
    raster = Image.new("L", (760, 510), 255)
    candidate = dict(value="0008", box=[100, 100, 200, 120])
    _, result = compare_confirmation(raster, candidate, read=lambda _: {
        "text": "No. 0008", "tokens": [word("No."), word("0008", (1, 0, 45, 30))],
    })
    assert result is None


def test_real_ocr_abstains_when_invoice_and_purchase_order_share_crop():
    from PIL import ImageDraw, ImageFont

    from operia.dataset import FONT_DIR

    raster = Image.new("L", (760, 510), 255)
    canvas = ImageDraw.Draw(raster)
    font = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 22)
    label = "Invoice # INV-008"
    canvas.text((30, 40), label, fill=0, font=font)
    box = list(canvas.textbbox((30, 40), label, font=font))
    candidate = dict(value="INV-008", box=box)
    _, confirmed = compare_confirmation(raster, candidate)
    assert confirmed is not None and confirmed["value"] == "INV-008"
    pos = (box[2] + 5, 40)
    canvas.text(pos, "PO-009", fill=0, font=font)
    candidate["box"] = [*box[:2], canvas.textbbox(pos, "PO-009", font=font)[2], box[3]]
    assert compare_confirmation(raster, candidate) == (None, None)
