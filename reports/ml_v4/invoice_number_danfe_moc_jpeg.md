# Localización del número DANFE MOC 7.0 en JPEG

El piloto pasó de **0/11 a 4/11** números correctos en JPEG de compresión fuerte de MOC 7.0. En compresión moderada el resultado combinado pasó de **2/11 a 10/11**. Los dos lotes conservaron los aciertos en PDF y dejaron vacíos los once recortes incompletos.

El OCR de página podía perder «DANFE» y «Chave de acesso» con compresión fuerte. Primero se ensayó un recorte ampliado que usa el título DANFE, «Documento auxiliar» y la posición de «Nº» y «Série». Busca el aviso de autenticidad y el dominio fiscal inmediatamente debajo en una columna a la derecha. El recorte se amplía 3× y se adelgazan los contornos oscuros mediante dilatación del fondo. Las cajas se proyectan sobre el original y dos relecturas deben coincidir en los nueve dígitos para completar el campo. [Localizador](../../operia/number_brazil_locator.py)

El primer ensayo expuso un fallo del filtro inicial. Se añadió una señal débil que abre el OCR localizado si el texto sobre el portal aparece en la franja superior derecha. Esta señal no basta para aceptar un número. La búsqueda vuelve a exigir los rótulos y sus relaciones espaciales antes de hacer las relecturas. La combinación permite recuperar capturas en las que el OCR de página pierde el título y mantiene la abstención ante un recorte incompleto. Todavía depende de que el aviso y los dígitos sean legibles y de que el encabezado siga esa distribución. La ruta queda en el piloto optativo. [Integración de inferencia](../../operia/invoice_inference.py)

## Evaluación

El commit `0c4f3f6` fijó el primer localizador y seis PDF MOC 7.0 nuevos para la prueba. Se generaron con XML públicos de ERP Brasil ya usados en otra plantilla. El primer ensayo recuperó cinco cajas de ese lote en diagnóstico directo y dos casos se pudieron confirmar. Por HTTP se obtuvieron 0/6 en JPEG fuerte. Tras revisar el filtro, `39d9bfc` fijó la corrección y un conjunto reservado de cinco XML distintos de BrazilFiscalReport y Danfe.NFe.Core. Se renderizaron todos con el mismo generador y se tomó la primera página. El segundo lote mide transferencia entre XML, con una sola plantilla MOC 7.0. [Primer manifiesto](invoice_number_danfe_moc_jpeg_manifest.json) · [Segundo manifiesto](invoice_number_danfe_moc_jpeg_second_manifest.json)

Se probó el piloto completo por HTTP con dos workers. Un acierto requiere el número exacto, incluidos los ceros a la izquierda, y una IoU mínima de 0,35 con la caja del encabezado. El diagnóstico mide la detección de caja y la confirmación a partir del recorte sin pasar por el filtro de página.

| Lote y revisión | PDF correctos | JPEG 64 % correctos | JPEG 53 % correctos | Recortes vacíos | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primer lote, anterior | 6/6 | 1/6 | 0/6 | 6/6 | 5,38 s |
| Primer lote, recorte sin corrección del filtro | 6/6 | 6/6 | 0/6 | 6/6 | 6,48 s |
| Primer lote, candidato final | 6/6 | 6/6 | 2/6 | 6/6 | 6,04 s |
| Segundo lote reservado, anterior | 4/5 | 1/5 | 0/5 | 5/5 | 3,66 s |
| Segundo lote reservado, candidato final | 4/5 | 4/5 | 2/5 | 5/5 | 4,11 s |
| Desarrollo, candidato final | 4/4 | 3/4 | 2/4 | 4/4 | 5,05 s |
| Regresión de otros diseños, candidato final | 6/8 | 6/8 | 2/8 | 8/8 | 4,88 s |
| Regresión ERP Brasil, candidato final | 4/4 | 4/4 | 3/4 | 4/4 | 4,39 s |

En JPEG fuerte, la ruta nueva localizó 5/6 cajas y confirmó 2/6 en diagnóstico directo sobre el primer lote. En el segundo lote localizó 2/5 y confirmó 2/5 en diagnóstico directo. Por HTTP se confirmaron 2/6 y 2/5, respectivamente. El p95 del segundo conjunto quedó por debajo de 5 s. El primer conjunto alcanzó 6,04 s, por encima del objetivo, y el conjunto de desarrollo alcanzó 5,05 s.

Pasaron 37 pruebas de inferencia y serving. En 128 solicitudes del comparativo final se conservaron los aciertos anteriores y hubo cero errores HTTP, propuestas incorrectas o confusiones con el recibo y la clave fiscal. La prueba unitaria del encabezado cubre el recibo duplicado, la falta del subtítulo o dominio, el recorte sin número y la posición del indicio de portal. El benchmark valida el hash de cada XML y del PDF completo o su raster. En el segundo lote Poppler puede variar el identificador interno del PDF al extraer la primera página. El hash del raster verifica que el contenido visual coincide.

## Reproducir

Clonar las revisiones de los manifiestos bajo el directorio de datos indicado. Para ERP Brasil y BrazilFiscalReport, usar las [fuentes públicas de los estudios previos](invoice_number_brazil_external.md#reproducir) y las [instrucciones de ERP Brasil](invoice_number_danfe_vertical.md#reproducir). Clonar `https://github.com/bsmoreno2910/Danfe.NFe.Core.git` en `brazil-external/sources/core` y fijar `d24b27840838c3fa4880f11d97b814d892bd1f8e`. El OCR usó Python 3.12.14, Tesseract 5.5.0, Pillow 13.0.0 y OpenCV 5.1.0.

```sh
repo="$PWD"
fixtures="$repo/private/ml-v4"
out="$fixtures/danfe-moc"
fiscal="$fixtures/brazil-external/sources/fiscalreport"
first="$repo/reports/ml_v4/invoice_number_danfe_moc_jpeg_manifest.json"
second="$repo/reports/ml_v4/invoice_number_danfe_moc_jpeg_second_manifest.json"
mkdir -p "$out/holdout" "$out/second" "$out/prior"
uv run --no-project --isolated --python 3.12 --with "$fiscal" \
  --with 'fpdf2==2.8.7' --with 'Pillow==13.0.0' --with 'phonenumbers==9.0.46' \
  --with 'python-barcode==0.16.1' --with 'qrcode==8.3.1' \
  --with 'defusedxml==0.7.1' --with 'fonttools==4.69.1' \
  python - "$fixtures" "$first" "$second" <<'PY'
from datetime import datetime, timezone
import json
from pathlib import Path
from subprocess import run
import sys

from brazilfiscalreport.danfe import Danfe, DanfeConfig, DanfeLayout

root, first, second = map(Path, sys.argv[1:])
for manifest in (first, second):
    for entry in json.loads(manifest.read_text()):
        source = root / entry["reference_path"]
        output = root / entry["path"]
        danfe = Danfe(source.read_text(), config=DanfeConfig(layout=DanfeLayout.MOC_7_0))
        danfe.set_creation_date(datetime(2026, 1, 1, tzinfo=timezone.utc))
        if manifest == first:
            danfe.output(str(output))
        else:
            raw = output.with_suffix(".full.pdf")
            danfe.output(str(raw))
            pattern = output.with_name(output.name.removesuffix("-1.pdf") + "-%d.pdf")
            run(["pdfseparate", "-f", "1", "-l", "1", str(raw), str(pattern)], check=True)
PY
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.number_brazil_external_benchmark \
  --root "$fixtures" --manifest "$second" --output "$out/second-all-modes.json"
uv run --locked --no-group research python -m operia.number_brazil_header_benchmark \
  --root "$fixtures" --manifest "$second" --output "$out/second-localization.json"
git archive 882488b | tar -x -C "$out/prior"
(
  cd "$out/prior" &&
  "$repo/.venv/bin/python" -m operia.number_brazil_external_benchmark \
    --root "$fixtures" --manifest "$second" --output "$out/second-prior-all-modes.json"
)
```

Para el primer lote, repetir ambos bancos con `--manifest "$first"`. El comparativo inicial se hizo en la revisión `0c4f3f6`. Para repetir el lote de desarrollo, usar la raíz `brazil-external` y `reports/ml_v4/invoice_number_danfe_reread_transfer_manifest.json`. Para la regresión de otros diseños, usar el manifiesto por defecto del benchmark HTTP. Para la regresión ERP Brasil, usar la raíz `danfe-vertical` y `reports/ml_v4/invoice_number_danfe_header_manifest.json`. El benchmark de tres brazos reproduce las decisiones del piloto completo bajo la clave `pilot_jpeg`. [Resultados por captura](invoice_number_danfe_moc_jpeg.json)

El siguiente paso es medir qué llamadas de OCR llevan al p95 por encima de 5 s y recortar trabajo repetido manteniendo los aciertos y los controles de abstención. Comparar a continuación la plantilla sucesora NT 2026.010 en un lote público distinto antes de ampliar el piloto.
