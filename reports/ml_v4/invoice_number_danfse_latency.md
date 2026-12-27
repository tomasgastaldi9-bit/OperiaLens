# Latencia de OCR DANFSe

El p95 del subconjunto DANFSe pasó de **4,89 s a 4,76 s** en dos rondas comparables. La reducción fue de 3 %.

En las 16 capturas DANFSe de la regresión, el perfil inicial midió 21,93 s en el OCR de página, 24,87 s en las 42 búsquedas de encabezado y 1,36 s en las relecturas de palabra. Parte del costo venía de probar las variantes JPEG de DANFE incluso después de reconocer un documento de servicios. El perfil sirve para atribuir el costo a etapas. La comparación de latencia se hizo aparte por HTTP.

El piloto usa una franja superior de 18,2 % para una página vertical con título DANFSe temprano y sin un título DANFE competidor en el OCR de página. Lee la franja con dos modos de segmentación. Cada región candidata requiere la etiqueta del número NFS-e, la clave en una fila superior, un vecino a la derecha y el límite inferior correspondiente a DPS o emisor. Si falta consenso de caja, puede buscar en la franja habitual de 28,5 %. Si las dos búsquedas ubican la misma casilla y las relecturas no concuerdan, el campo queda vacío. Para DANFSe con título inequívoco se omiten las rutas de rescate JPEG específicas de DANFE. El campo sigue sujeto a confirmación y exclusión de identificadores competidores. [Localizador](../../operia/number_brazil_locator.py) · [Integración](../../operia/invoice_inference.py)

## Comparación por HTTP

Se usaron el mismo raster, configuración de OCR y dos workers por revisión. Se repitió dos veces el subconjunto DANFSe de la regresión y el lote reservado, invirtiendo el orden de revisiones en la segunda ronda. La regresión mixta se ejecutó una vez por revisión. Los cuatro PDF reservados de BrazilFiscalReport provienen de los XML públicos anotados en el manifiesto. El valor se coteja con el XML y la caja requiere IoU de al menos 0,35. Se incluyen PDF, dos JPEG degradados y un recorte que corta el número conservando la clave fiscal. [Manifiesto reservado](invoice_number_danfse_latency_manifest.json)

| Lote | Solicitudes por revisión | p95 anterior | p95 candidato | Números correctos |
| --- | ---: | ---: | ---: | ---: |
| DANFSe de regresión | 32 | 4,89 s | 4,76 s | 10 → 12 |
| DANFSe reservado | 32 | 5,93 s | 5,42 s | 4 → 6 |
| Regresión mixta DANFE y DANFSe | 32 | 4,97 s | 4,74 s | 14 → 15 |

Pasaron 49 pruebas. En 192 solicitudes HTTP se conservaron todos los aciertos previos y los recortes quedaron vacíos. Hubo cero errores HTTP, números incorrectos, claves fiscales o copias de recibo sugeridas. Los demás campos coincidieron en todas las comparaciones. Las cajas de los aciertos previos también coincidieron. Hubo un JPEG adicional confirmado en cada cohorte DANFSe, en ambas rondas.

El perfil secuencial registró 42 búsquedas de encabezado por revisión. Su tiempo acumulado pasó de 24,87 s a 19,57 s. Se observaron 15 y 18 relecturas de palabra, respectivamente.

El siguiente paso es medir por separado el costo del retorno al encabezado ancho en JPEG DANFSe. En el lote reservado, las dos solicitudes más lentas fueron el JPEG al 64 % del caso con CNPJ alfanumérico. El p95 reservado quedó en 5,42 s y todavía supera el objetivo de 5 s. La muestra mide la plantilla nacional con cuatro PDF reservados de un mismo generador.

## Reproducir

Usar las fuentes y revisiones de la [regresión externa](invoice_number_brazil_external.md#reproducir). Los cuatro PDF reservados se encuentran en la misma revisión de BrazilFiscalReport. La medición usó Python 3.12.14, Tesseract 5.5.0, Pillow 13.0.0 y OpenCV 5.1.0 con un presupuesto de dos CPU.

```sh
repo="$PWD"
root="$repo/private/ml-v4"
out="$root/danfse-latency"
mkdir -p "$out/prior"
git archive 0d4d1f8 | tar -x -C "$out/prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$root" --before "$out/prior" --groups service_regression service_holdout regression \
  --output "$out/comparison.json"
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$root" --profile --groups service_regression --output "$out/after-profile.json"
(
  cd "$out/prior" &&
  PYTHONPATH="$PWD" "$repo/.venv/bin/python" "$repo/operia/number_brazil_latency_benchmark.py" \
    --root "$root" --profile --groups service_regression --output "$out/before-profile.json"
)
```

[Resultados por captura y ronda](invoice_number_danfse_latency.json)

La suite se ejecutó con dependencias de serving y sin las de investigación.

```sh
OPERIA_VERIFY_LEAN=1 uv run --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py tests/test_number_pilot_gate.py \
  tests/test_number_role_evidence.py tests/test_number_brazil_locator.py tests/test_session41.py
```
