"""Synthetic Brazilian invoice headers for serving and browser smoke tests."""
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from operia.dataset import FONT_DIR
from operia.invoice_io import canonical_box


def fixture(kind, *, partial=False):
    size = (1090, 1020)
    raster = Image.new("L", size, 255)
    draw = ImageDraw.Draw(raster)
    font_path = str(FONT_DIR / "DejaVuSans.ttf")
    title = ImageFont.truetype(font_path, 31)
    label_font = ImageFont.truetype(font_path, 19)
    value_font = ImageFont.truetype(font_path, 19)
    number = "726181"

    def put(x, y, text, font=label_font):
        draw.text((x, y), text, fill=24, font=font)
        return draw.textbbox((x, y), text, font=font)

    def access_row(y):
        _, _, right, _ = put(54, y, "CHAVE DE ACESSO")
        put(right + 28, y, "35261123010405000978550070000000000000000000", value_font)

    put(54, 19, "DANFE" if kind == "danfe" else "DANFSe", title)
    put(645, 23, "MODELO SEM VALOR FISCAL 0-0")
    if kind == "danfe":
        put(54, 106, "NÚMERO")
        box = put(317, 106, number, value_font)
        put(625, 106, "SÉRIE")
        put(753, 106, "10", value_font)
        put(54, 71, "TIPO NF")
        put(625, 71, "EMISSÃO")
        access_row(154)
        put(54, 193, "PROTOCOLO")
        put(317, 193, "53462479484")
    else:
        access_row(66)
        put(54, 106, "NÚMERO DA NFS-e")
        put(425, 106, "COMPETÊNCIA")
        put(425, 130, "15/11/2026", value_font)
        box = put(54, 130, number, value_font)
        put(54, 171, "NÚMERO DA DPS")
        put(54, 198, "534329", value_font)
        put(425, 171, "SÉRIE DA DPS")
    put(54, 475, "SERVIÇOS E PRODUTOS")
    put(680, 475, "VALOR TOTAL")
    put(54, 550, "Material de teste")
    put(680, 550, "236,00")
    if partial:
        raster = raster.crop((0, 0, size[0], (box[1] + box[3]) // 2))

    output = BytesIO()
    raster.save(output, format="PNG")
    return output.getvalue(), dict(number=None if partial else number,
                                   box=None if partial else canonical_box(box, *size))
