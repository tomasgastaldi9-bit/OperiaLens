# Piloto de números DANFE y DANFSe en el worker

Se habilita con `OPERIA_REVIEW_NUMBER_BRAZIL=1`. Compose y el worker toman el valor `0` por defecto. `/ready` expone el estado como `number_brazil_recovery`. Se usa el campo existente de número de factura, con evidencia de imagen y estado `review_required`.

El piloto se ejecuta después de las reglas habituales de número, solo si el resultado está vacío, la ruta es Tesseract y hay indicios del formato brasileño en el encabezado. El localizador valida el contexto completo y corrobora el número con dos lecturas. Tiene un presupuesto propio de hasta cinco segundos dentro de los primeros 22 segundos de inferencia. Al agotarse, la solicitud conserva el resultado previo. [Prototipo y diagnóstico de OCR](invoice_number_brazil.md)

## Medición por HTTP

El commit `932f8be` fijó el código y el protocolo. Se enviaron las mismas capturas a dos instancias locales de Uvicorn con el ajuste desactivado y activado, con dos workers y hasta dos solicitudes concurrentes en cada ejecución. El reloj mide el envío de la captura y la recepción de la respuesta del endpoint `/v1/extract`. La preparación del corpus y el arranque de los workers quedan fuera de esa medición.

El lote incluye 54 capturas de seis diseños brasileños nuevos, 2 archivos públicos de NFePHP usados durante el desarrollo y 6 controles de los ejemplos en inglés. Cada diseño incluye cuatro controles de abstención. Se prueban un campo vacío, una captura con rótulos competidores y dos recortes parciales. Los JPEG se evaluaron al 64 % con calidad 42 y al 53 % con calidad 32. Se exigieron coincidencia exacta del número e IoU de al menos 0,35 con la caja de referencia. [Métricas y manifiesto](invoice_number_brazil_worker.json)

| Grupo | Piloto desactivado | Piloto activado |
| --- | ---: | ---: |
| DANFE sintético | 0/15 | 9/15 |
| DANFSe sintético | 0/15 | 10/15 |
| Ejemplos públicos | 0/2 | 2/2 |
| JPEG al 64 % (subconjunto) | 0/6 | 1/6 |
| JPEG al 53 % (subconjunto) | 0/6 | 0/6 |

El piloto recuperó 21 números adicionales en 124 solicitudes HTTP. El p95 de la solicitud completa pasó de 0,44 a 0,85 s. La solicitud más lenta con el piloto tardó 2,35 s. Todas las solicitudes respondieron correctamente dentro del límite de 25 s, y el p95 quedó por debajo de la compuerta de 5 s.

Hubo cero sugerencias incorrectas nuevas, cero propuestas en regiones de claves de acceso y cero sugerencias nuevas en los doce recortes. Las propuestas anteriores y los demás campos coincidieron entre las dos configuraciones. Se conservaron las 61 recuperaciones de LedgerLens y FATURA2 en 320 solicitudes de regresión con el piloto brasileño activo. Pasaron 36 pruebas de Python y 9 de navegador. Se verificó la interpolación de la variable de Compose en ambos estados. [Protocolo de regresión anterior](invoice_number_pilot.md#reproducir-la-validaci%C3%B3n)

En el diagnóstico de los doce JPEG, 3 quedaron sin región, 1 sin palabra aislada y 7 llegaron a la lectura de la zona sin confirmar el número exacto. Se recuperó un caso.

## Reproducir

Usar Python 3.12.14, Pillow 13.0.0, Tesseract 5.5.0 con inglés y las fuentes DejaVu Sans y Serif. Preparar los archivos públicos `danfe.pdf` y `danfse.png` según el [manifiesto](invoice_number_locale_public.json) y el [procedimiento anterior](invoice_number_locales.md#reproducir).

```sh
out=private/ml-v4/brazil-worker
mkdir -p "$out"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_brazil_worker_benchmark \
  --check --public-root private/ml-v4/number-locales/public --output "$out/reserved.json"

OPERIA_VERIFY_LEAN=1 uv run --isolated --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_number_brazil_locator.py tests/test_serving.py tests/test_real_invoice.py \
  tests/test_number_pilot_gate.py tests/test_number_role_evidence.py tests/test_number_header_review.py \
  tests/test_number_label_review.py
```

Las regresiones de LedgerLens y FATURA2 se reproducen con `OPERIA_REVIEW_NUMBER_BRAZIL=1` y los dos comandos del piloto anterior con `--check`. [Cohortes y comandos](invoice_number_pilot.md#reproducir-la-validaci%C3%B3n)

## Prioridad siguiente

Mantener la activación optativa. Comparar preprocesados de recorte y dos lecturas en JPEG brasileños reservados, priorizando los casos donde se localizó la zona sin confirmar el valor. El criterio es aumentar las recuperaciones con evidencia y conservar cero fallos nuevos con claves y recortes dentro del presupuesto de latencia.
