# Aviso de recaptura con evidencia cerca del número de factura

Se compara el aviso del [ensayo de calidad de captura](invoice_capture_quality.md), basado en la proporción de palabras del encabezado con confianza OCR de al menos 80, con una variante que usa la confianza del identificador en la fila de una etiqueta de número. Cuando hay una sola etiqueta inequívoca, se busca un identificador completo a su derecha en la misma fila. Se excluyen fechas y filas con un indicio de orden de compra. Un identificador único aporta su confianza OCR. Si no hay un identificador único, la señal local es cero. Cuando falta una etiqueta utilizable, se aplica la confianza global. Las dos reglas permiten continuar sin recaptura ante una confirmación o un fallo de proceso.

Se calibran ambos umbrales de la variante con 15 facturas FATURA2, tres de cada plantilla del lote de desarrollo. La búsqueda maximiza avisos útiles con un máximo del 10 % de avisos innecesarios. Los empates favorecen menos avisos innecesarios y umbrales menores. El comparador global conserva el umbral publicado de 0,85.

## Evaluación

El conjunto reservado usa [LedgerLens Synthetic Invoices](https://huggingface.co/datasets/Fawaz0ibra/ledgerlens-synthetic-invoices), un generador distinto de FATURA2. Se eligen los originales de las posiciones 21 a 30 por orden de hash de índice, dentro de cada combinación de diseño A/B y presencia de orden de compra. Se verifica que los ID y hashes de imagen no coincidan con los 80 originales de los dos lotes LedgerLens previos. Cada original tiene seis variantes.

| Variante | Transformación |
| --- | --- |
| Imagen reducida | 55 % de las dimensiones, JPEG 35 |
| Desenfoque leve | Gaussiano de 0,00125 × ancho en píxeles, JPEG 90 |
| Desenfoque fuerte | Gaussiano de 0,0025 × ancho en píxeles, JPEG 90 |
| Recorte izquierdo | Se elimina el 24 % izquierdo, JPEG 90 |
| Recorte derecho | Se elimina el 28 % derecho, JPEG 90 |
| Recorte superior | Se elimina el 22 % superior, JPEG 90 |

La región de referencia se proyecta y se corta en los límites de la captura. Una región ausente se cuenta por separado. FATURA2 usa contención del 80 % dentro de la fila anotada y LedgerLens usa IoU de al menos 0,35 con la caja del número. Un aviso innecesario es el que se emitiría cuando Tesseract leyó un token exacto en esa región. Un aviso útil corresponde a una captura en la que no se leyó ese token. El criterio reservado exige como máximo el 10 % de avisos innecesarios y más de la mitad de capturas sin lectura exacta detectadas. Esta medición usa el OCR como referencia de lectura y abarca 280 capturas de 40 originales.

La ruta usa Tesseract 5.5.0, ampliación del encabezado 3×, PSM 6 y confirmación de palabra en recorte PSM 7. Se ejecuta bajo el presupuesto aislado de 25 s para la fase de encabezado, 1.536 MiB de espacio de direcciones por proceso de OCR y límite blando de CPU de 20 s. Las confirmaciones se puntúan por separado, ya que el aviso solo interviene si el número queda sin confirmar.

## Reproducir

Ejecutar con Python 3.12.14, Pillow 13.0.0, Tesseract 5.5.0 con inglés y los entornos bloqueados del repositorio. El código y el criterio se publicaron en `a04c311` antes del OCR reservado. Preparar FATURA2 y LedgerLens según el [ensayo de FATURA2](number_worker_benchmark.md) y el [ensayo por columnas](number_column_locator.md).

```sh
prior=private/ml-v4/number-worker
ledger=private/ml-v4/ledgerlens
work_dir=private/ml-v4/local-recapture
mkdir -p "$work_dir"

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.ledgerlens_number_cohort \
  --parquet "$ledger/test.parquet" --offset 20 --output "$work_dir/reserved"

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.invoice_local_recapture_benchmark \
  --development "$prior/fatura" --reserved "$work_dir/reserved" \
  --previous "$ledger/rendered" "$ledger/reserved" --output "$work_dir/results.json"
```

## Resultados

En desarrollo la regla local fijó un umbral de 1,00 para la proporción global y de 100 para la confianza del identificador. Detectó 51 de 57 capturas sin lectura exacta y avisó innecesariamente en 2 de 48 legibles. El comparador global detectó 43 de 57 y no avisó en capturas legibles. En LedgerLens las dos reglas tomaron las mismas decisiones. Detectaron las 124 capturas sin lectura exacta y avisaron innecesariamente en 137 de 156 legibles, un 87,8 %. El conjunto reservado superó la sensibilidad exigida y quedó fuera del máximo del 10 % de avisos innecesarios.

| Perfil reservado | Lecturas exactas en región | Confirmaciones correctas | Avisos útiles | Avisos innecesarios |
| --- | ---: | ---: | ---: | ---: |
| Original | 39 | 5 | 1 | 34 |
| Imagen reducida | 39 | 10 | 1 | 29 |
| Desenfoque leve | 19 | 0 | 21 | 19 |
| Desenfoque fuerte | 0 | 0 | 40 | 0 |
| Recorte izquierdo | 39 | 4 | 1 | 35 |
| Recorte derecho | 20 | 0 | 20 | 20 |
| Recorte superior | 0 | 0 | 40 | 0 |

Cada perfil tiene 40 capturas. En el recorte superior, 39 regiones quedaron fuera del encuadre. En el izquierdo, se conservó el token exacto en 39 capturas pese a la pérdida de contexto. La ruta produjo 19 confirmaciones correctas, cero falsas confirmaciones y cero confusiones con órdenes de compra en el lote reservado. En desarrollo hubo tres confirmaciones incorrectas. Las 280 fases aisladas terminaron dentro de sus límites, con p95 de 1,03 s. Pasaron 33 pruebas. [Métricas y manifiesto](invoice_local_recapture.json)

Una segunda pasada de diagnóstico sobre los originales reprodujo 39 lecturas exactas en la región y solo cinco candidatas. Las cinco tenían el valor y la caja correcta y pasaron la confirmación. En el diseño A hubo 20 lecturas exactas y cero candidatas. En el diseño B hubo 19 lecturas exactas y cinco candidatas confirmadas. El aviso sigue en evaluación porque interpreta esas abstenciones de asociación como motivo de recaptura.

**Siguiente experimento.** Usar los originales ya vistos para diagnosticar qué condiciones de asociación eliminan los números del diseño A. Probar una regla geométrica de fila que conserve cajas y exija corroboración, con pruebas de valores competidores y órdenes de compra. Evaluar la mejora en documentos nuevos antes de retomar el aviso. El criterio de recuperación pide al menos ocho confirmaciones correctas nuevas con evidencia y cero confirmaciones incorrectas nuevas.
