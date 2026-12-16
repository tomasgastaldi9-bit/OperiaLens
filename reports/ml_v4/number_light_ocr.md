# OCR liviano para números de factura degradados

Se compara Tesseract 5.5.0 con RapidOCR 1.4.4 y ONNX Runtime 1.23.2 en CPU. Ambos leen el 42 % superior ampliado 3×. RapidOCR usa los modelos PP-OCRv4 del paquete, sin ejecutar clasificación de orientación. Los polígonos por carácter se agrupan en palabras según los espacios de la lectura original. La agrupación exige que los caracteres y polígonos reportados se correspondan y conserva signos y ceros iniciales.

La métrica de lectura exige una palabra exacta en la región anotada, antes de asignarla a un campo. La métrica de sugerencia exige que el localizador vigente o el de columnas proponga el valor y que Tesseract PSM 7 lo confirme como palabra completa en el recorte. En FATURA2, la anotación abarca toda la fila. Al menos el 80 % del área de la caja propuesta debe pertenecer a esa región. El respaldo solo actúa cuando el extractor y el acuerdo de página se abstienen y no hay una región utilizable.

## Desarrollo y evaluación reservada

Se tomaron tres originales por plantilla de las cinco del [ensayo anterior de FATURA2](number_worker_benchmark.md), en el orden del manifiesto. Sus 15 copias degradadas se usaron para comparar los modos 6 y 11 de Tesseract y lados máximos de 960 y 1.536 píxeles en RapidOCR. Se elige una configuración por motor priorizando ejecuciones válidas, lecturas exactas, menos errores nuevos, aciertos nuevos y menor p95, en ese orden. Tesseract PSM 6 se conserva como referencia en la evaluación.

El lote reservado incluye 40 originales de las mismas cinco plantillas, con IDs y hashes distintos de los lotes anteriores, y sus 40 copias al 55 % en JPEG de calidad 35. Se usan plantillas compartidas para medir cambios de OCR sobre diseños comparables. El criterio de calidad pide al menos ocho aciertos nuevos con evidencia en degradadas, cero errores nuevos y conservación de los resultados previos.

Cada llamada de OCR se mide en frío bajo 1.536 MiB de espacio de direcciones y los límites de CPU de 20 s y 22 s. La fase adicional comparte un máximo de 25 s de reloj entre preparación, lectura y confirmación. El benchmark registra el p95 de OCR sobre todas las capturas y el de la fase adicional sobre los casos elegibles. La inferencia primaria y el cómputo del servicio quedan fuera de esa medición. Para una eventual integración se requiere verificar también esos tiempos y el costo acumulado en el worker.

## Reproducir

Usar Python 3.12.14, Tesseract 5.5.0 con inglés y las dependencias de RapidOCR fijadas en `runtimes/rapid/requirements.txt`. El código y el criterio se fijaron en el commit `15be427` antes de procesar el lote reservado. Preparar el lote previo con los comandos del [benchmark de memoria](number_worker_benchmark.md).

```sh
work_dir=private/ml-v4/light-ocr
prior=private/ml-v4/number-worker
mkdir -p "$work_dir"
uv venv "$work_dir/runtime" --python 3.12
uv pip install --python "$work_dir/runtime/bin/python" -r runtimes/rapid/requirements.txt

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.fatura_number_worker_cohort \
  --fatura "$prior/fatura-source" --exclude "$prior/fatura/manifest.json" --output "$work_dir/reserved"

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_light_ocr_benchmark \
  --development "$prior/fatura" --reserved "$work_dir/reserved" \
  --rapid-python "$work_dir/runtime/bin/python" --output "$work_dir/results.json"
```

| ONNX | SHA-256 |
| --- | --- |
| Detección PP-OCRv4 | `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9` |
| Reconocimiento PP-OCRv4 | `48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b` |
| Clasificador cargado por el paquete | `e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c` |

## Resultados

Los cuatro ajustes terminaron las 15 capturas de desarrollo dentro de los límites y registraron cero lecturas exactas en la región. Por latencia se eligieron PSM 11 para Tesseract y lado máximo de 1.536 píxeles para RapidOCR.

| Motor y ajuste | Lecturas exactas en la región, originales | Aciertos nuevos con evidencia, originales | Lecturas exactas en la región, degradadas | Aciertos nuevos con evidencia, degradadas | p95 de la fase adicional en degradadas |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tesseract PSM 6 | 40/40 | 23 | 0/40 | 0 | 0,30 s |
| Tesseract PSM 11 | 39/40 | 22 | 0/40 | 0 | 0,28 s |
| RapidOCR 1.536 px | 0/40 | 0 | 0/40 | 0 | 1,30 s |

Las 80 lecturas de cada configuración terminaron dentro de los límites del proceso. Las tres configuraciones conservaron los cuatro aciertos originales del acuerdo de página y tuvieron cero errores nuevos. Ninguna alcanzó el umbral de ocho aciertos en degradadas. La ruta de producción conserva su configuración. Pasaron 28 pruebas. [Resultados y manifiesto](number_light_ocr.json)

### Diagnóstico en desarrollo

- RapidOCR juntó etiqueta e identificador. Al buscar dentro de la fila un token que comienza con una etiqueta literal de número —`Invoice number`, `Invoice ID`, `Invoice no.` o `Invoice #` sin espacios— y comparar el resto del token con la referencia, hubo 15 coincidencias de 15 en originales y cero en degradadas. Esta comprobación de texto usó las cajas completas del token y quedó fuera de la política de sugerencias.
- Al recortar directamente la fila anotada con `date_crop` y ejecutar Tesseract PSM 7, se leyeron 14 de 15 originales y cero degradadas. Este diagnóstico usa las referencias para elegir el recorte. Con RapidOCR a 1.536 píxeles se observaron cero palabras independientes exactas en ese recorte para ambas condiciones.
- Al variar únicamente la escala dentro de la misma codificación JPEG calidad 35, Tesseract PSM 6 leyó el número exacto en la región en 0/15 al 55 %, 4/15 al 70 %, 14/15 al 85 % y 12/15 al 100 %. Se reescalaron los píxeles de la imagen original con Lanczos antes del JPEG y se aplicó después el mismo OCR de encabezado. Esta medición de desarrollo evidencia sensibilidad al tamaño y a la codificación en las cinco plantillas.

**Siguiente experimento.** Medir una escalera de escala y compresión en facturas reservadas. Comparar mantener el original con generar copias y calibrar una señal de baja legibilidad para orientar la recaptura. Medir números nuevos con evidencia, errores y solicitudes de recaptura sobre capturas que sí se podían leer. Mantener el criterio de al menos ocho aciertos degradados nuevos con evidencia, cero errores nuevos y cumplimiento de los límites del worker.
