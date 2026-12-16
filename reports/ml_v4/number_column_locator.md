# Número de factura por fila y columna

El ensayo conserva las respuestas del extractor, el acuerdo de página y el localizador de encabezado anterior. Cuando estas rutas se abstienen y el encabezado es elegible, la variante busca una etiqueta inequívoca de número de factura. Exige una sola etiqueta en el encabezado y un identificador completo alineado en la misma fila. El valor queda entre la etiqueta y una tercera celda sin dígitos. Cada separación horizontal mide al menos dos alturas de la etiqueta. La superposición vertical cubre al menos la mitad de la menor altura entre etiqueta y valor.

La tercera celda permite los encabezados bilingües aunque el modelo inglés de PaddleOCR lea ruido en el texto árabe. La variante se abstiene ante órdenes de compra reconocibles en la fila, fechas con formato común y valores competidores. Cada candidato nuevo exige una lectura de palabra completa en Tesseract PSM 7 con caja dentro de la propuesta de Paddle. La caja confirmada es la de Tesseract proyectada a la página. La variante se ejecuta en el benchmark.

## Lotes y criterio

Se reprodujo el diagnóstico con los 40 documentos ya evaluados de LedgerLens. El lote reservado toma los siguientes diez índices por orden de hash en cada una de las cuatro combinaciones de diseño A/B y presencia o ausencia de orden de compra. La selección parte del mismo Parquet de prueba, con revisión y checksum fijados y sin anomalías. El benchmark comprueba IDs y hashes de imagen disjuntos. Cada lote mide 40 originales y sus 40 copias al 55 % de tamaño en JPEG calidad 35.

La comparación se fijó en el commit `d6fc102` antes de ejecutar OCR sobre el lote reservado. La referencia es la ruta anterior con confirmación de línea o palabra. El criterio requiere al menos ocho aciertos nuevos con evidencia en las degradadas, cero errores nuevos en ambas condiciones y conservación de los aciertos previos. Un acierto exige texto exacto e IoU de caja de al menos 0,35. Se contabilizan las confusiones con el valor de orden de compra por separado.

## Reproducir

Usar Python 3.12, Tesseract 5.5.0 con inglés y los entornos bloqueados del repositorio. Preparar los pesos de Paddle con el preflight del [ensayo de localización](number_paddle_locator.md) y el Parquet y lote diagnóstico según el [ensayo de confirmación](number_word_confirmation.md). El detector de encabezado usa lado máximo de 1.600 píxeles y dos procesos Paddle. Estas ejecuciones usan dos CPU disponibles y limitan a un hilo los runtimes indicados.

```sh
work_dir=private/ml-v4/ledgerlens

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.ledgerlens_number_cohort \
  --parquet "$work_dir/test.parquet" --output "$work_dir/reserved" --after-diagnostic

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_column_benchmark \
  --directory "$work_dir/rendered" --output "$work_dir/column-diagnostic.json"

uv run --locked --no-group research python -m operia.number_column_benchmark \
  --directory "$work_dir/reserved" --exclude "$work_dir/rendered" \
  --output "$work_dir/column-reserved.json"
```

El resultado del diagnóstico publicado reutiliza los tokens Paddle de la corrida anterior mediante `--diagnostic-cache`. Las cajas y la lectura Tesseract se recalculan. El lote reservado usa OCR desde la imagen. Las versiones registradas fueron Python 3.12.14, Pillow 13.0.0, PaddlePaddle 3.3.1 y PaddleOCR 3.8.0. Los hashes corresponden a los archivos `inference.pdiparams`.

| Modelo | SHA-256 |
| --- | --- |
| PP-OCRv5 mobile det | `afa1820cb16c1fd0dad589d0f8b389139061c1ef6d68019685fd07be997dda5b` |
| PP-OCRv5 mobile rec inglés | `3ec8a97ed6cefe8568d3e2ee90bb193299b566a7661aa4fd52d224b96b59f66b` |

## Resultados

En el lote de diagnóstico, la asociación por columna recuperó las 36 lecturas exactas previamente observadas. Tesseract confirmó las 36 con evidencia tanto en originales como en degradadas. En ambas condiciones se confirmaron 18 de las 20 facturas con orden de compra y 18 de las 20 sin orden. La lectura de línea completa también coincidió en estas confirmaciones. El aumento observado se atribuye a la asociación entre etiqueta y valor.

| Lote reservado | Confirmaciones previas con evidencia | Confirmaciones nuevas con evidencia | Errores nuevos | Confusiones con orden de compra |
| --- | ---: | ---: | ---: | ---: |
| Originales | 0/40 | 39/40 | 0 | 0 |
| Degradadas | 0/40 | 39/40 | 0 | 0 |

En cada condición se confirmaron 20/20 números en facturas con orden de compra y 19/20 en facturas sin orden. La separación vertical mediana entre las cajas anotadas del número y la orden fue de 108 píxeles en los originales. La regla se abstuvo en una captura de cada condición. La lectura de línea coincidió en las 39 confirmaciones de cada condición. El ensayo superó el umbral de calidad. La ruta anterior se abstuvo en todo el lote, por lo que estas capturas aportan evidencia de recuperación y de errores nuevos, con cero aciertos previos para evaluar regresiones.

La mediana del encabezado y recorte con el detector cargado fue de 7,73 s en originales y de 7,42 s en degradadas. Los dos procesos Paddle tardaron 303,65 s en conjunto para las 80 capturas. El pico de RSS de cada proceso en el lote fue de 1.001 MiB y 966 MiB. La prueba se realizó fuera del worker principal. Pasaron 24 pruebas de asociación, OCR, benchmarks y preservación de la ruta de servicio. [Métricas reproducibles](number_column_locator.json)

**Siguiente experimento.** Ejecutar esta ruta en un proceso aislado bajo los límites de 1.536 MiB de espacio de direcciones, 20 s de CPU y 25 s de tiempo total. Medir p95, fallos y aciertos nuevos sobre un lote reservado con más diseños. La ruta debe conservar el criterio de calidad y respetar esos límites para pasar a una prueba optativa del servicio.
