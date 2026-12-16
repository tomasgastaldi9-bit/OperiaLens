# Número de factura por columnas bajo los límites del worker

Se evaluó la regla congelada tras LedgerLens con el detector móvil de PaddleOCR, lado máximo de 1.600 píxeles y confirmación mediante recorte de Tesseract. Se conservaron las respuestas del extractor y del acuerdo de página. El encabezado adicional solo se procesó cuando esas rutas se abstuvieron y faltaba una región utilizable.

## Datos y criterio

La evaluación usa 40 originales de cinco plantillas de [FATURA2-invoices](https://huggingface.co/datasets/mathieu1256/FATURA2-invoices), un corpus sintético externo con licencia CC BY 4.0 declarada por el espejo. Los diseños son distintos de LedgerLens. El materializador toma las primeras cinco plantillas del conjunto de prueba ML V4 con al menos ocho documentos anotados disponibles, ordenadas por SHA-256 del nombre. En cada una selecciona ocho archivos nuevos por el hash de su nombre y comprueba los hashes de las imágenes frente a los lotes anteriores de FATURA2. El Parquet y su revisión se verifican antes de leerlo. Se evalúa cada imagen original y al 55 % en JPEG de calidad 35.

FATURA2 anota la fila completa del número. Se exige coincidencia exacta del valor y que al menos el 80 % de la caja de evidencia quede dentro de la fila. FATURA2 no aporta una referencia de orden de compra para esta prueba. El criterio de calidad exige ocho aciertos degradados nuevos frente a la asociación previa, cero errores nuevos y conservación de los aciertos anteriores.

## Medición del proceso

La comparación sin límites usa el mismo OCR de encabezados en lote que el informe de LedgerLens. La variante acotada inicia un proceso Paddle nuevo para cada encabezado elegible. Aplica antes del arranque 1.536 MiB de espacio de direcciones y 20 s de CPU con límite duro de 22 s, tal como los configura el worker primario. El supervisor corta el grupo de procesos a los 25 s de reloj. Se registra el p95 tanto de intentos como de respuestas correctas del proceso, usando el percentil de rango más cercano. Un tiempo corto de fallo no representa una respuesta de OCR. El tiempo acotado incluye el arranque y la detección de Paddle. La preparación de la página y la confirmación de Tesseract quedan fuera de esa medida, por lo que un resultado positivo exigiría medir luego la solicitud completa.

## Reproducir

Ejecutar desde la raíz con Python 3.12.14, Pillow 13.0.0, PaddlePaddle 3.3.1, PaddleOCR 3.8.0 y Tesseract 5.5.0 con inglés. Preparar el entorno y los pesos de Paddle mediante el [preflight de localización](number_paddle_locator.md). La prueba usa los pesos fijados en el [ensayo de asociación por columnas](number_column_locator.md). En el entorno se disponía de dos CPU y se ejecutaron hasta dos procesos Paddle a la vez.

```sh
work_dir=private/ml-v4/number-worker
mkdir -p "$work_dir/fatura-source"

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.fatura_number_worker_cohort \
  --fatura "$work_dir/fatura-source" --output "$work_dir/fatura"

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_worker_benchmark \
  --directory "$work_dir/fatura" --output "$work_dir/results.json"
```

El código del benchmark se publicó en `8776a2d` antes de ejecutar OCR en el lote reservado.

## Diagnóstico adicional de memoria

En la copia degradada de `ledgerlens-01040`, ya usada en el ensayo anterior, se repitió el proceso en frío con lados máximos de 1.600, 1.280, 960 y 640 píxeles. Paddle agotó el espacio de direcciones al asignar memoria durante la detección en los cuatro intentos. La prueba usa un solo encabezado del lote anterior y sirve para comprobar si reducir el tamaño de entrada basta en ese caso.

Para repetirla, preparar el encabezado y su solicitud JSON con `prepare` de `operia.number_word_benchmark` o con `expanded_header(image_page(data))` sobre la captura devuelta por `load_capture`. El runner requiere el ID, la ruta y el SHA-256 del PNG, y las claves `profile` y `split`. Ejecutar `runtimes/paddle/ocr_runner.py` con esa solicitud y el lado indicado bajo `timeout 25s prlimit --as=1610612736:1610612736 --cpu=20:22 --`.

## Resultados en facturas reservadas

| Condición | Capturas | OCR acotado exitoso / intentos | p95 de intentos acotados | Aciertos con evidencia en la ruta anterior, sin límite | Aciertos nuevos por columnas, sin límite |
| --- | ---: | ---: | ---: | ---: | ---: |
| Originales | 40 | 0/26 | 1,86 s | 30 | 0 |
| Degradadas | 40 | 0/40 | 1,94 s | 0 | 0 |

Los 66 intentos acotados fallaron al asignar memoria. El p95 corresponde al tiempo hasta el fallo. El acuerdo de página conservó sus nueve aciertos con evidencia en originales. La asociación anterior del encabezado aportó otros 21 aciertos originales con evidencia fuera del límite. La asociación por columnas no añadió sugerencias en ninguna condición, incluso sin límite. Los umbrales de calidad y de ejecución quedaron incumplidos.

Al inspeccionar los tokens de Paddle antes de la asociación, el número exacto apareció en la región anotada de 14 de los 26 originales elegibles y en una de las 40 degradadas. Se buscó un token completo cuyo texto igualara la referencia y cuya caja cumpliera el criterio de la fila. Las cajas obtenidas tras la relectura del recorte pueden producir aciertos adicionales en la métrica final. En la única degradada con un token exacto, la fila agrupada por OCR carecía de la etiqueta de número admitida. Pasaron 26 pruebas. La ruta sigue en evaluación. [Métricas por captura y plantilla](number_worker_benchmark.json)

**Siguiente experimento.** Comparar la lectura de encabezado de Tesseract con una alternativa OCR ligera y medir cuántos números exactos aparecen en la región correcta antes de asociar columnas. Ajustar en un lote de desarrollo y validar en otros documentos reservados. El objetivo de integración sigue siendo al menos ocho aciertos degradados nuevos con evidencia, cero errores nuevos y cumplimiento de los límites del worker.
