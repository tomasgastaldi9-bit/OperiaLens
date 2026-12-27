# Límite «Número do DPS» en DANFSe

En WeasyPrint, los números correctos pasaron de **0 a 12** en dos rondas sobre las mismas 30 capturas por revisión. El p95 de la comparación pasó de **6,52 s a 5,44 s**.

## Cambio

En la plantilla de WeasyPrint aparece «Número do DPS» en la fila siguiente a la del número de factura. El localizador ahora acepta «Número da DPS» y «Número do DPS» como límites inferiores de esa casilla. Sigue buscando «Número da NFS-e» para abrirla, con la clave de acceso arriba y un rótulo vecino a la derecha. El cambio corta el recorte antes de la fila DPS para que el texto de esa fila no afecte la doble lectura del número. El OCR del número aún debe pasar la confirmación de valor y caja. [Localizador](../../operia/number_brazil_locator.py) · [Prueba de las dos variantes](../../tests/test_number_brazil_locator.py)

## Medición

Se compararon `6b4a607` y `fcf345a` por HTTP con dos workers y las mismas capturas para cada revisión. El lote WeasyPrint se ejecutó dos veces con el orden invertido en la segunda ronda. La regresión mixta y los otros DANFSe reservados se ejecutaron una vez. Los aciertos requieren el número exacto y una intersección sobre unión (IoU) de al menos 0,35 con la caja anotada. Los recortes son negativos y deben quedar vacíos. [Manifiesto de WeasyPrint](invoice_number_danfse_wide_transfer_manifest.json) · [Resultados por captura](invoice_number_danfse_dps_boundary.json)

| Lote | Solicitudes por revisión | p95 anterior | p95 candidato | Números correctos |
| --- | ---: | ---: | ---: | ---: |
| WeasyPrint | 60 | 6,52 s | 5,44 s | 0 → 12 |
| Regresión mixta | 32 | 5,25 s | 4,83 s | 15 → 15 |
| DANFSe reservado anterior | 16 | 6,10 s | 5,04 s | 3 → 3 |

| Perfil WeasyPrint | Solicitudes por revisión | Antes | Después |
| --- | ---: | ---: | ---: |
| PDF | 10 | 0 | 10 |
| JPEG 64 % | 10 | 0 | 2 |
| JPEG 53 % | 10 | 0 | 0 |
| JPEG −3° | 10 | 0 | 0 |
| JPEG +3° | 10 | 0 | 0 |
| Recorte incompleto vacío | 10 | 10 | 10 |

En ambas rondas se confirmaron los cinco PDF de WeasyPrint y el mismo JPEG al 64 %.

Pasaron 56 pruebas. En 216 solicitudes HTTP se conservaron los aciertos previos y quedaron vacíos todos los recortes incompletos. No hubo errores HTTP, sugerencias incorrectas ni confusiones con la clave o el recibo. Los demás campos coincidieron. Los números y las cajas de ambos lotes de regresión también coincidieron.

En el perfil separado de WeasyPrint hubo 18 capturas con búsquedas compacta y ancha. 0 devolvieron un número con un solo escaneo ancho después de los dos modos compactos. Las mediciones provienen de los mismos cinco documentos y sus variantes controladas.

El siguiente paso es instrumentar la ruta de JPEG DANFSe por perfil para distinguir si falla el reconocimiento de los rótulos, la localización de la casilla o la doble lectura. En WeasyPrint se recuperó un solo JPEG moderado por ronda y ningún JPEG fuerte o inclinado. El p95 por HTTP sigue sobre el objetivo de 5 s. La comparación usa los mismos cinco PDF renderizados y sus variantes controladas.

## Reproducir

Preparar los cinco documentos con [las instrucciones de WeasyPrint](invoice_number_danfse_wide_transfer.md#reproducir) y los PDF de [regresión externa](invoice_number_brazil_external.md#reproducir). Los DANFSe reservados adicionales están en la misma revisión de BrazilFiscalReport indicada en el [manifiesto reservado](invoice_number_danfse_latency_manifest.json). La medición usó Python 3.12.14, Tesseract 5.5.0, OpenCV 5.1.0, Pillow 13.0.0 y dos CPU disponibles en cgroups.

```sh
root="$PWD/private/ml-v4"
out="$root/danfse-dps"
mkdir -p "$out/prior"
git archive 6b4a607 | tar -x -C "$out/prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$root" --before "$out/prior" --groups service_transfer --rounds 2 \
  --output "$out/service_transfer.json"
for group in regression service_holdout; do
  uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
    --root "$root" --before "$out/prior" --groups "$group" --rounds 1 --output "$out/$group.json"
done
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$root" --profile --groups service_transfer --output "$out/profile.json"
OPERIA_VERIFY_LEAN=1 uv run --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py tests/test_number_pilot_gate.py \
  tests/test_number_role_evidence.py tests/test_number_brazil_locator.py tests/test_session41.py \
  tests/test_external_header_benchmark.py
```
