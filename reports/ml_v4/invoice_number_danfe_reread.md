# Segunda confirmación del número DANFE en JPEG

La confirmación adicional recuperó uno de los dos JPEG de ERP Brasil que quedaban sin número. Las capturas de compresión fuerte pasaron de 2/4 a 3/4. BrazilFiscalReport MOC 7.0 mantuvo los mismos aciertos de la revisión previa, incluidos 0/4 JPEG de compresión fuerte.

El diagnóstico de los JPEG al 53 % de escala y calidad 32 mostró lecturas que coincidían con la referencia con confianza insuficiente para la política anterior. También hubo puntuación mal reconocida. Se compararon variantes sobre la caja ya aislada. El umbral global de Otsu y el adelgazamiento de los bordes de los dígitos produjeron lecturas completas en los casos de desarrollo. En ese lote se usaron los cinco XML de ERP Brasil del estudio anterior. La comparación de localización y relectura se puede repetir con el banco de diagnóstico. [Banco](../../operia/number_brazil_header_benchmark.py)

El localizador conserva la vía anterior y prueba la pareja adicional cuando la confirmación queda incompleta, únicamente en la ruta de JPEG con encabezado DANFE localizado por contexto fiscal. La primera alternativa binariza el recorte con Otsu. La segunda aplica una dilatación 2×2 sobre el fondo claro de la imagen ampliada para adelgazar los trazos oscuros. El rescate exige nueve dígitos idénticos, confianza mínima de 55 en ambas lecturas y cajas superpuestas al proyectarlas sobre la página. Una lectura previa de nueve dígitos con confianza de al menos 25 veta un valor alternativo si discrepa. Ambos preprocesados usan el mismo OCR y la misma imagen, así que sus errores pueden estar correlacionados. La ruta añade trabajo dentro del presupuesto previo y queda en el piloto optativo. [Implementación](../../operia/number_brazil_locator.py)

## Resultados

El commit `a599ddc` fijó la lógica y el manifiesto de transferencia antes de ejecutar la evaluación. Se reusó el lote de cuatro XML de ERP Brasil que había quedado reservado en el estudio anterior. El resultado previo de ese lote ya era conocido. Para transferencia se emplearon cuatro PDF públicos de BrazilFiscalReport en la plantilla MOC 7.0. Tres reutilizan XML de la regresión con una plantilla distinta. El cuarto, `nfe_retirada`, añade una referencia XML nueva. Los cuatro PDF y sus XML se verificaron por hash. [Manifiesto de transferencia](invoice_number_danfe_reread_transfer_manifest.json)

Cada lote incluye el PDF, dos JPEG y un recorte que conserva la clave fiscal pero corta el número. Se cuenta un acierto si coincide el número íntegro con los ceros iniciales y el IoU de la caja es al menos 0,35. La comparación usa las mismas capturas y los mismos dos workers por ejecución. [Resultados por captura](invoice_number_danfe_reread.json)

| Lote y revisión del piloto completo | PDF correctos | JPEG 64 % correctos | JPEG 53 % correctos | Recortes vacíos | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ERP Brasil anterior | 4/4 | 4/4 | 2/4 | 4/4 | 3,40 s |
| ERP Brasil con segunda confirmación | 4/4 | 4/4 | 3/4 | 4/4 | 3,32 s |
| BrazilFiscalReport MOC 7.0 anterior | 4/4 | 3/4 | 0/4 | 4/4 | 3,20 s |
| BrazilFiscalReport MOC 7.0 con segunda confirmación | 4/4 | 3/4 | 0/4 | 4/4 | 3,13 s |
| Regresión DANFE y DANFSe | 6/8 | 6/8 | 0/8 | 8/8 | 3,91 s |

En desarrollo, las dos confirmaciones recuperaron 10/10 JPEG frente a 6/10 de la ruta previa a partir de las mismas 10 cajas. En el lote de ERP Brasil ya reservado, el laboratorio localizó las mismas 8 cajas y reprodujo el aumento de 6/8 a 7/8 lecturas correctas. En la captura restante, Otsu leyó el valor correcto, pero ninguna otra lectura lo corroboró. El campo quedó vacío.

En BrazilFiscalReport, los métodos de diagnóstico localizaron 0/4 cajas con compresión fuerte. En compresión moderada, el OCR del encabezado en gris localizó y confirmó 4/4 sin el filtro de página, mientras que el endpoint confirmó 3/4. La diferencia justifica medir la cadena desde la detección inicial del formato. Tres PDF comparan el cambio de plantilla sobre XML conocidos, por lo que este lote mide transferencia de diseño con evidencia limitada sobre documentos nuevos.

En 240 solicitudes de esta etapa no hubo errores HTTP, sugerencias incorrectas ni confusiones con el recibo o la clave de acceso fiscal. Se verificó por ID, perfil y hash que la mejora conservó los aciertos anteriores. DANFSe siguió por debajo del umbral del piloto con 5/12 capturas completas correctas. Pasaron 36 pruebas de la suite de serving. La prueba nueva cubre la recuperación, el desacuerdo entre preprocesados, el veto de una lectura previa y la falta de superposición.

## Reproducir

Preparar los lotes del [estudio de ERP Brasil](invoice_number_danfe_header.md#reproducir) y de la [regresión externa](invoice_number_brazil_external.md#reproducir). Los archivos MOC 7.0 se incluyen en la misma revisión ya fijada de BrazilFiscalReport. Ejecutar desde la raíz del repositorio, con Python 3.12.14, Pillow 13.0.0, OpenCV 5.1.0 y Tesseract 5.5.0.

```sh
repo="$PWD"
out="$repo/private/ml-v4/danfe-reread"
erp="$repo/private/ml-v4/danfe-vertical"
external="$repo/private/ml-v4/brazil-external"
transfer="$repo/reports/ml_v4/invoice_number_danfe_reread_transfer_manifest.json"
mkdir -p "$out/prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_brazil_external_benchmark \
  --manifest reports/ml_v4/invoice_number_danfe_header_manifest.json \
  --root "$erp" --output "$out/reserved.json"
uv run --locked --no-group research python -m operia.number_brazil_external_benchmark \
  --manifest "$transfer" --root "$external" --output "$out/transfer.json"
git archive d496452 | tar -x -C "$out/prior"
(
  cd "$out/prior" &&
  "$repo/.venv/bin/python" -m operia.number_brazil_external_benchmark \
    --manifest "$transfer" --root "$external" --output "$out/transfer-prior.json"
)
uv run --locked --no-group research python -m operia.number_brazil_external_benchmark \
  --root "$external" --output "$out/regression.json"
uv run --locked --no-group research python -m operia.number_brazil_header_benchmark \
  --manifest reports/ml_v4/invoice_number_danfe_unlabeled_manifest.json \
  --root "$erp" --output "$out/development.json"
uv run --locked --no-group research python -m operia.number_brazil_header_benchmark \
  --manifest reports/ml_v4/invoice_number_danfe_header_manifest.json \
  --root "$erp" --output "$out/reserved-localization.json"
uv run --locked --no-group research python -m operia.number_brazil_header_benchmark \
  --manifest "$transfer" --root "$external" --output "$out/transfer-localization.json"
```

El siguiente paso es adaptar y medir la localización del encabezado en JPEG comprimido de BrazilFiscalReport MOC 7.0. La medición debe separar cuántas cajas se recuperan y cuántas relecturas coinciden, y repetir los controles de clave, recibo y recorte antes de ampliar la activación.
