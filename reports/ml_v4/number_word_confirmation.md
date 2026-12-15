# Confirmación del número de factura por palabra

Se compara la confirmación actual de línea completa con una variante que también acepta un token completo. Ambas comparten localización PaddleOCR y la misma lectura Tesseract PSM 7 de cada recorte. La variante conserva las confirmaciones aceptadas y añade una sugerencia solo si el último token coincide exactamente con el candidato, los tokens anteriores son una etiqueta de factura admitida y la caja del token queda al menos en un 80 % dentro del candidato de PaddleOCR. Se proyecta la caja de la palabra a la página. Una etiqueta de orden de compra, un identificador competidor o un valor parcial dejan la sugerencia vacía.

La comprobación previa usa los 14 recortes degradados guardados por el experimento de margen. Verifica el reconocimiento por palabra con sus salidas originales. La evaluación de localización y de proyección se ejecuta en un corpus externo nuevo.

## Lote reservado y criterio

Se usa [LedgerLens Synthetic Invoices](https://huggingface.co/datasets/Fawaz0ibra/ledgerlens-synthetic-invoices), revisión `68380c7fc2c5257b40d4b6f2013f0626b11d45f9`, licencia Apache-2.0, generado por el proyecto LedgerLens con semilla 20261122. Los documentos son sintéticos bilingües en árabe e inglés. Se seleccionan solo registros sin anomalía del Parquet de prueba. Se toman diez por combinación de diseño (A o B) y presencia de orden de compra, ordenados por el hash SHA-256 del índice. Las referencias incluyen número, orden cuando existe y cajas publicadas por el generador. Se comprueba que no se repitan hashes de imagen dentro de la muestra ni con Hyperbots.

Los 40 originales tienen copias degradadas al 55 % y JPEG calidad 35. El modelo de Tesseract sigue usando inglés. Se comparan los aciertos con evidencia y errores contra extractor, acuerdo de página y confirmación de línea completa. El criterio para considerar una prueba local sigue siendo al menos ocho aciertos degradados nuevos respecto de la línea completa, cero errores nuevos y conservación de los aciertos previos. El paso a una prueba del servicio también requiere respetar los límites del worker documentados en el ensayo de localización.

## Reproducir

Con los cinco lotes anteriores de Hyperbots preparados, Tesseract 5.5.0 con inglés y el entorno Paddle instalado según el informe de localización, ejecutar desde la raíz.

```sh
work_dir=private/ml-v4/ledgerlens
prior=private/ml-v4/hyperbots
mkdir -p "$work_dir"
curl -fLsS 'https://huggingface.co/datasets/Fawaz0ibra/ledgerlens-synthetic-invoices/resolve/68380c7fc2c5257b40d4b6f2013f0626b11d45f9/data/test-00000-of-00001.parquet' -o "$work_dir/test.parquet"
uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.ledgerlens_number_cohort \
  --parquet "$work_dir/test.parquet" --output "$work_dir/rendered"
OMP_THREAD_LIMIT=1 uv run --locked --no-group research python -m operia.number_word_benchmark \
  --directory "$work_dir/rendered" --previous "$prior/rendered" "$prior/reserved" "$prior/confirmation" "$prior/localization" "$prior/margin" \
  --output "$work_dir/word-results.json"
```

El ensayo reutiliza las cajas de palabras de Tesseract y verifica su posición dentro de la caja de PaddleOCR. El tiempo del encabezado reporta detección con Paddle y confirmación con el motor cargado. Las dos decisiones se calculan sobre una sola llamada a Tesseract. El costo de cargar Paddle y el tiempo del lote se informan aparte.

Se acotó a 1.600 píxeles el lado mayor que entra al detector de Paddle para este ensayo. Durante la primera ejecución, las imágenes de LedgerLens generaban encabezados de hasta 4.665 píxeles y el detector tardó hasta 24 s por encabezado observado. Se interrumpió esa pasada antes de obtener métricas de extracción y se fijó el límite para todo el lote. La API de Paddle proyecta las cajas a los píxeles del encabezado original y la prueba conserva el mismo recorte Tesseract para ambos métodos.

La ejecución publicada divide las entradas de manera alternada entre dos procesos Paddle independientes, con un hilo de cómputo por proceso en el entorno de dos CPU. Las latencias por encabezado se miden con ambos procesos activos. La partición y la regla de confirmación se mantienen fijadas.

## Resultados

En el diagnóstico de Hyperbots, dos de los diez recortes bien localizados contienen una palabra exacta con prefijo admitido según la nueva regla. Ninguno de los otros cuatro recortes pasó ese filtro. Esta comprobación reutiliza los PNG guardados del recorte y evalúa solo la coincidencia de tokens. La prueba unitaria verifica la proyección al documento. Otra prueba usa Tesseract real y verifica que una orden de compra junto al número provoque abstención.

| LedgerLens | Capturas | Candidatos emitidos por el localizador | Confirmaciones por línea | Confirmaciones nuevas por palabra |
| --- | ---: | ---: | ---: | ---: |
| Originales | 40 | 0 | 0 | 0 |
| Degradadas | 40 | 0 | 0 | 0 |

En 36 de las 40 capturas de **cada condición**, Paddle leyó el número exacto en su región y el valor seguía a la etiqueta en su fila. En esos 36 casos, las cajas excedían la distancia permitida de seis alturas de texto y había texto a la derecha que la regla de asociación no admite. La muestra contiene 20 facturas con orden de compra anotada. La separación vertical mediana entre ambas cajas es de 108 píxeles en la imagen original. El ensayo de token con ambos identificadores en una misma línea se cubre en la prueba de OCR real.

El tiempo mediano del encabezado fue 7,59 s en originales y 7,21 s en degradadas. La separación de los recortes no alcanzó el umbral de integración porque el filtro de asociación no generó candidatos en este corpus. Los resultados de la evaluación son sobre facturas sintéticas. [Métricas, cohortes y diagnóstico](number_word_confirmation.json)

**Siguiente experimento.** Asociar «Invoice number» con el valor en la columna de datos de su fila, con compatibilidad explícita para la etiqueta bilingüe en la tercera columna. Medir primero cuántas de las 36 lecturas existentes llegan a candidatas con evidencia y luego aplicar confirmación por palabra. Reservar nuevos documentos para medir errores con órdenes de compra.

Pasaron 26 pruebas. [Código de ejecución](https://github.com/tomasgastaldi9-bit/OperiaLens/commit/6bd520a)
