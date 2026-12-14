from PIL import Image

from operia.dataset import SIZE
from operia.number_header_reread import HEADER_FRACTION, header_tokens, read_header_number


def token(text, box):
    return dict(text=text, box=box, image_box=box, confidence=95)


def test_header_tokens_are_projected_to_full_page(monkeypatch):
    raster = Image.new("L", SIZE, 255)

    def read(path, psm, dpi):
        with Image.open(path) as cropped:
            assert cropped.width == SIZE[0] * 3
            assert abs(cropped.height / 3 - SIZE[1] * HEADER_FRACTION) < 1
        assert psm == 6 and dpi == 300
        return dict(tokens=[token("INV-008", [390, 180, 510, 216])])

    monkeypatch.setattr("operia.number_header_reread.recognize", read)
    result = header_tokens(raster)
    assert result[0]["box"] == result[0]["image_box"] == [130, 60, 170, 72]


def test_header_agreement_preserves_zero_and_invoice_evidence():
    raster = Image.new("L", SIZE, 255)
    tokens = [
        token("Invoice", [20, 40, 60, 52]), token("#", [64, 40, 70, 52]),
        token("INV-008", [76, 40, 121, 52]), token("PO", [20, 62, 34, 74]),
        token("PO-001", [45, 62, 84, 74]),
    ]
    reading, status = read_header_number(raster, read_header=lambda _: tokens,
                                         read_value=lambda _: {"text": "INV-008"})
    assert status == "confirmed"
    assert reading == {"value": "INV-008", "box": [76, 40, 121, 52]}
    assert read_header_number(raster, read_header=lambda _: tokens,
                              read_value=lambda _: {"text": "PO-001"}) == (None, "unconfirmed_header_read")


def test_purchase_order_alone_cannot_trigger_value_recrop():
    raster = Image.new("L", SIZE, 255)
    tokens = [token("Purchase", [20, 40, 60, 52]), token("Order", [64, 40, 91, 52]),
              token("PO-001", [95, 40, 131, 52])]
    assert read_header_number(raster, read_header=lambda _: tokens, read_value=None) == (
        None, "no_header_candidate"
    )
