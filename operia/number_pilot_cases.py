"""Make synthetic invoice-review cases and an offline timing worksheet."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from operia.dataset import FONT_DIR, SIZE

SCENARIOS = ("inline", "column", "near-margin", "cut", "missing", "competing")
DEMO_CASES = (
    ("number-recovery.png", "inline", "INV-09018"),
    ("number-cutoff.png", "label-at-edge", "INV-09021"),
    ("number-complete.png", "near-margin", "INV-09020"),
)


def make_image(number, scenario, serial):
    raster = Image.new("L", SIZE, 255)
    draw = ImageDraw.Draw(raster)
    font = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 21)
    for text, x, y in (("INVOICE", 37, 25), ("Example Office Supply", 37, 62),
                       ("Issue date", 37, 130), ("12/08/2026", 770 if scenario == "label-at-edge" else 355, 130),
                       ("Subtotal: 25.00", 37, 240), ("Tax: 2.00", 37, 279), ("Total: 27.00", 37, 316)):
        draw.text((x, y), text, font=font, fill=20)
    if scenario == "inline":
        draw.text((37, 96), "Invoice number: " + number, font=font, fill=20)
    elif scenario == "label-at-edge":
        draw.text((758, 96), "Invoice number:", font=font, fill=20, anchor="ra")
        draw.text((770, 96), number, font=font, fill=20)
    elif scenario in ("near-margin", "cut"):
        draw.text((758 if scenario == "near-margin" else 778, 96),
                  "Invoice number: " + number, font=font, fill=20, anchor="ra")
    else:
        draw.text((37, 96), "Invoice number", font=font, fill=20)
        draw.text((622, 96), "Reference", font=font, fill=20)
        if scenario != "missing":
            draw.text((350, 96), number, font=font, fill=20)
        if scenario == "competing":
            draw.text((510, 96), f"PO-{200 + serial}", font=font, fill=20)
    return raster


def write_cases(output):
    captures = output / "capturas"
    captures.mkdir(parents=True, exist_ok=True)
    keys = []
    for group, offset in (("A", 0), ("B", 1)):
        for index, scenario in enumerate(SCENARIOS, 1):
            case = f"{group}{index:02}"
            serial = 9017 + offset*30 + index
            number = f"INV-{serial:05}"
            make_image(number, scenario, serial).save(captures / f"{case}.png")
            expected = "" if scenario in ("cut", "missing") else number
            keys.append((case, scenario, expected))
    with (output / "referencias.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("caso", "escenario", "numero_que_se_puede_verificar"))
        writer.writerows(keys)
    with (output / "medicion.csv").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow(("revisor_anonimo", "caso", "modo", "duracion_ms", "numero_verificado", "pidio_otra_captura"))
    (output / "LEEME.md").write_text(
        "# Ejercicio sintético de revisión\n\n"
        "Usá el worker Python con OPERIA_REVIEW_NUMBER_LABEL=1 y abrí /review?numberEdgeReview=1. "
        "En el modo de control, configurá OPERIA_REVIEW_NUMBER_HEADER=0. En el modo piloto, usá 1. "
        "Reiniciá la API al cambiar de modo para cargar la configuración del worker.\n\n"
        "Revisá los seis casos de un grupo con la segunda lectura deshabilitada y los seis del otro grupo con ella habilitada. "
        "Invertí el orden y la asignación de grupos entre revisores. Mantené el aviso de etiqueta habilitado en ambos modos.\n\n"
        "Empezá a medir cuando aparecen los campos extraídos y terminá al verificar el número. Registrá el número verificado "
        "o dejalo vacío si los dígitos no están disponibles. Completá medicion.csv sin abrir referencias.csv.\n\n"
        "Al cerrar el ejercicio, compará el valor con referencias.csv. Informá aciertos, números incompletos confirmados, "
        "pedidos de otra captura y mediana de tiempo por modo, con el número de revisores y casos.\n",
        encoding="utf-8",
    )


def write_demo(output):
    output.mkdir(parents=True, exist_ok=True)
    for filename, scenario, number in DEMO_CASES:
        make_image(number, scenario, 0).save(output / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    (write_demo if args.demo else write_cases)(args.output)
