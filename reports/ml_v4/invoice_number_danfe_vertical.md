# Bloque vertical del número de DANFE

La regla recuperó el número en siete capturas DANFE en el lote que motivó el cambio. En tres documentos de un generador independiente, la prueba de transferencia quedó en cero recuperaciones. La evidencia sostiene la mejora para el diseño con «Nº» y «Série» sin justificar una activación más amplia.

El piloto reconoce la secuencia «Nº» y valor con «Série» debajo, siempre que el título DANFE esté encima del número y la etiqueta de clave de acceso a la derecha. El rótulo «Série» debe comenzar en la columna de «Nº». Un bloque duplicado o una serie ausente dejan el campo vacío. Tras ubicar la caja, el piloto conserva la confirmación OCR habitual, la comparación de cajas y el presupuesto de tiempo. [Implementación](../../operia/number_brazil_locator.py)

Esta asociación usa evidencia de geometría y texto. Buscar la primera secuencia numérica permitiría tomar el número del recibo superior o un fragmento de la clave. Releer toda la página tampoco resuelve qué caja es la fuente del valor. Exigir las relaciones del encabezado principal mejora la precisión de la evidencia y limita la cobertura cuando falta un rótulo.

## Reproducción del fallo y regresión

Se ejecutó la misma comparación HTTP del estudio anterior tras fijar la regla en `aa65ae8`. El estudio anterior sirve como diagnóstico y regresión. [Lote, referencias y protocolo anterior](invoice_number_brazil_external.md)

En las 96 solicitudes del lote de diagnóstico, los DANFE pasaron de 0 a 7 de 12 capturas completas. Se recuperaron los cuatro PDF y tres JPEG al 64 %. Los DANFSe conservaron sus 5 de 12 aciertos. Los ocho recortes quedaron vacíos y hubo cero confusiones con claves de acceso o copias del recibo. El p95 de la configuración con piloto fue de 3,88 s y la solicitud más larga tardó 3,91 s. Las 96 solicitudes respondieron correctamente.

## Transferencia a otro generador

Los tres documentos de ERP Brasil se fijaron en `2de6eef` mediante sus XML de prueba y los hashes de las páginas renderizadas. Proceden de fixtures de PE, SP y PR. Se evaluaron el PDF completo, dos reducciones JPEG y un recorte que corta el número principal, elimina la copia del recibo y conserva la clave. Se compararon tres configuraciones del worker por HTTP. Un acierto exige el número exacto y un IoU de al menos 0,35 con la caja principal. [Manifiesto externo](invoice_number_danfe_vertical_manifest.json)

En 36 solicitudes hubo 0 de 9 números recuperados, 3 de 3 recortes correctamente vacíos y cero sugerencias incorrectas. El p95 con el piloto fue de 2,31 s. En los tres PDF de ERP Brasil, el número principal aparece en una línea con dígitos y «Série» debajo. El «Nº» impreso en el recibo superior se mantiene como evidencia separada.

## Reproducir

El worker usa Python 3.12.14 y Tesseract 5.5.0 con inglés. La segunda fuente se renderizó con LibreOfficeDev 26.8.0.0.alpha0 y Python 3.10.22. La fecha del PDF puede variar, así que se comprueba el hash del raster producido por PDFium antes de evaluar las capturas.

```sh
out="$PWD/private/ml-v4/danfe-vertical"
mkdir -p "$out"
git clone https://github.com/erpbrasil/erpbrasil.edoc.pdf.git "$out/erp"
git -C "$out/erp" checkout --detach d9118ff1b947a9c0bf899efc5f56b9a6904cc255
(
  cd "$out/erp" &&
  uv run --python 3.10 --isolated --with . python - "$out" <<'PY'
import sys
from pathlib import Path
from erpbrasil.edoc.pdf.base import ImprimirXml

for state in ("26", "35", "41"):
    source = sorted(Path("tests/xml").glob(f"{state}*.xml"))[0]
    output = Path(sys.argv[1]) / f"erp-{state}.pdf"
    ImprimirXml.imprimir(caminho_xml=str(source.resolve()), output_dir=str(output))
PY
)
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_brazil_external_benchmark \
  --manifest reports/ml_v4/invoice_number_danfe_vertical_manifest.json \
  --root "$out" --output "$out/transfer-http.json"
```

Pasaron 38 pruebas de inferencia y serving. El caso unitario incluye el recibo con el mismo número y comprueba que la caja seleccionada pertenece al encabezado principal. [Métricas por captura](invoice_number_danfe_vertical.json)

## Prioridad siguiente

Mantener el piloto optativo. Probar una asociación para el encabezado principal que imprime el número sin el rótulo «Nº». Usar la alineación con el título y «Série», la posición de la clave y una segunda lectura de la caja. Validar con documentos nuevos y conservar los controles de recibo y recorte.
