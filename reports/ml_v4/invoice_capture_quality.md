# Calidad de captura y recaptura de facturas

El flujo web envía el `File` original al backend de extracción. El JPEG de vista previa sirve para mostrar el documento. El worker rasteriza la imagen para OCR y limita el lado a 2.200 píxeles. El ensayo mide qué ocurriría si la entrada de extracción llegara reducida o recomprimida.

## Lotes y medición

Se usaron 15 facturas de desarrollo, tres por plantilla del [ensayo anterior](number_worker_benchmark.md), y 40 originales nuevos de [FATURA2](https://huggingface.co/datasets/mathieu1256/FATURA2-invoices) repartidos entre cinco plantillas, ocho por cada una. Se excluyeron IDs y hashes de los dos lotes de FATURA2 usados en los ensayos recientes. La selección y el SHA-256 del Parquet se verificaron antes del OCR. FATURA2 es sintético y cada original se evalúa varias veces, por lo que las 520 capturas reservadas representan 40 facturas distintas.

Se compara el JPEG original del corpus con copias al 55 %, 70 %, 85 % y 100 % de sus dimensiones, cada una codificada a calidad JPEG 35, 70 y 90. La captura del 100 % es una recompresión. La lectura busca una palabra exacta dentro de la región anotada antes de asociarla al campo. Una sugerencia se cuenta como correcta con evidencia cuando se confirma con Tesseract PSM 7 en el recorte y al menos el 80 % de la caja cae dentro de esa región. La ruta de encabezado usa Tesseract PSM 6 y se ejecuta sobre todas las capturas para aislar el efecto de la imagen. Se mide preparación, OCR y recorte en un presupuesto compartido de 25 s, con 1.536 MiB de espacio de direcciones y 20 s de CPU como límite blando por proceso de OCR. Las cifras corresponden a esta ruta experimental.

## Señal de recaptura

El indicador usa la proporción de palabras de encabezado con confianza OCR de al menos 80. Se calibra un umbral de 0 a 1 en incrementos de 0,05 en las 195 capturas de desarrollo. Se elige el que más avisa sobre capturas sin lectura exacta, con un máximo del 10 % de avisos sobre capturas que contienen una lectura exacta. Los desempates favorecen menos avisos innecesarios y un umbral menor. La decisión real solo utiliza la confianza, el estado de ejecución y si existe un número confirmado. Las referencias se usan al calibrar y puntuar. Un aviso útil significa que el encabezado carecía del número exacto según este OCR. El ensayo no mide si el usuario puede tomar otra foto.

Como comparación se mide pedir recaptura siempre que el OCR termine sin confirmar un número. Para el efecto de preservar el original se emparejan las facturas por ID y se cuentan las confirmaciones correctas que el original salva, las que se pierden y los errores nuevos. El criterio anterior de calidad se contrasta con la copia del 55 % a JPEG 35 y exige ocho confirmaciones correctas adicionales, cero errores nuevos y conservación de aciertos.

## Reproducir

Usar Python 3.12.14, Pillow 13.0.0 y Tesseract 5.5.0 con inglés. La ruta y los criterios se fijaron en el commit `1e160d2`. Los comandos para preparar los dos lotes previos y el Parquet están en el [ensayo de OCR liviano](number_light_ocr.md).

```sh
prior=private/ml-v4/number-worker
light=private/ml-v4/light-ocr
work_dir=private/ml-v4/capture-quality
mkdir -p "$work_dir"

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.fatura_number_worker_cohort \
  --fatura "$prior/fatura-source" --output "$work_dir/reserved" \
  --exclude "$prior/fatura/manifest.json" --exclude "$light/reserved/manifest.json"

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.invoice_capture_quality_benchmark \
  --development "$prior/fatura" --reserved "$work_dir/reserved" --output "$work_dir/results.json"
```

## Resultados reservados

| Captura | Números exactos en la fila | Confirmados con evidencia | Confirmaciones incorrectas | Avisos innecesarios |
| --- | ---: | ---: | ---: | ---: |
| Original | 40/40 | 39 | 0 | 0 |
| 55 % · JPEG 35 | 0/40 | 0 | 0 | 0 |
| 55 % · JPEG 70 | 3/40 | 0 | 0 | 3 |
| 55 % · JPEG 90 | 3/40 | 1 | 1 | 3 |
| 70 % · JPEG 35 | 19/40 | 4 | 0 | 15 |
| 70 % · JPEG 70 | 31/40 | 21 | 4 | 10 |
| 70 % · JPEG 90 | 32/40 | 20 | 2 | 8 |
| 85 % · JPEG 35 | 35/40 | 25 | 0 | 9 |
| 85 % · JPEG 70 | 38/40 | 35 | 0 | 2 |
| 85 % · JPEG 90 | 38/40 | 36 | 1 | 1 |
| 100 % · JPEG 35 | 35/40 | 32 | 1 | 0 |
| 100 % · JPEG 70 | 39/40 | 38 | 0 | 0 |
| 100 % · JPEG 90 | 40/40 | 40 | 0 | 0 |

Conservar el original frente a la copia al 55 % en JPEG 35 salvó 39 confirmaciones correctas, con cero errores nuevos y cero pérdidas. La recompresión al 100 % en JPEG 90 confirmó un número adicional en este lote. Las 520 ejecuciones de la fase aislada terminaron dentro del límite. El mayor p95 entre las trece configuraciones fue de 0,33 s. Pasaron 30 pruebas.

En desarrollo el umbral elegido fue de 0,85. Marcó 64 de 72 capturas sin lectura exacta y 12 de 123 capturas con lectura exacta. En reservado detectó 150 de 167 capturas sin lectura exacta, el 89,8 %. También marcó 51 de 353 capturas legibles, el 14,4 %, por encima del objetivo del 10 %. Pedir recaptura ante toda abstención habría detectado 157 de 167 y generado 63 avisos innecesarios. Con la copia al 70 % en JPEG 35 la señal marcó 15 de las 19 capturas legibles. El indicador queda en evaluación. [Métricas por variante y manifiesto](invoice_capture_quality.json)

**Siguiente experimento.** Mantener el original como entrada y calibrar un aviso no bloqueante usando la evidencia cerca de la etiqueta de número y la confianza global. Fijar el objetivo del 10 % de avisos innecesarios, medir sensibilidad y falsas confirmaciones y reservar un generador distinto de FATURA2. Incluir desenfoque y recortes que simulen fotos antes de integrar la señal.
