# Abstención ante números de factura truncados por el borde

En el [ensayo de recaptura](invoice_recapture_recheck.md), la ruta anterior confirmó nueve prefijos incorrectos. Los nueve aparecieron en recortes derechos y su evidencia terminaba a cinco píxeles o menos del borde canónico. Aquí se evalúa una abstención tras la confirmación de encabezado. Solo se lee la caja confirmada y la imagen de OCR. El umbral de distancia está en píxeles de la página canónica de 760 × 510. La señal de tinta es la proporción de filas de la caja con intensidad menor a 160 en la última columna del raster gris. Se compara un veto de distancia de cinco píxeles con otro que combina distancia y tinta.

## Lotes y criterio

En desarrollo se usan los 40 documentos de FATURA2 del ensayo anterior. El lote reservado incluye 40 originales nuevos, ocho por cada una de las mismas cinco plantillas. El materializador verifica el Parquet y excluye por ID y hash los cuatro lotes recientes de FATURA2 y los utilizados históricamente. La comprobación de disjunción se repite en el benchmark.

Se conservan los siete perfiles originales, reducidos, desenfocados y recortados del ensayo de recaptura. Para desafiar la hipótesis del borde se agregan dos recortes al 80 % y al 94 % de la anchura de la región anotada del número, medidos desde la izquierda de esa región. Se agregan dos recortes completos con dos y cinco píxeles de margen en el raster fuente. Todos esos perfiles adicionales usan JPEG 90. Las anotaciones de FATURA2 abarcan la fila. Solo se cuentan como lecturas recuperables y como confirmaciones correctas las verificadas por texto exacto y evidencia dentro de la región transformada. Se denomina caso de prefijo truncado a una confirmación incorrecta que coincide con un prefijo estricto del número y cuyo recorte corta la región anotada. Su caja y valor de referencia se usan en la preparación y evaluación, fuera del veto.

Se elige la combinación de distancia e intensidad que bloquea más prefijos y luego más errores en desarrollo, conservando todos los números correctos. Los desempates favorecen menor distancia y mayor proporción de tinta. El criterio reservado pide bloquear todos los prefijos truncados observados y conservar todas las confirmaciones correctas, con cobertura de casos completos a cinco píxeles o menos. Se mide la recaptura separadamente sobre las 280 capturas de los siete perfiles originales. Se mantienen los umbrales de confianza 0,35 y 50 del ensayo anterior. Se evalúa volver a aplicar ese aviso tras abstenerse y también emitirlo directamente ante evidencia de borde.

Tesseract PSM 6 lee el encabezado y PSM 7 confirma el recorte. Se usa el localizador alineado si los anteriores se abstienen. La fase de encabezado mantiene un presupuesto de 25 s compartido, 1.536 MiB de espacio de direcciones y límite blando de CPU de 20 s por proceso de OCR. Las pruebas son sintéticas y se ejecutan fuera del extractor principal.

## Reproducir

Usar Python 3.12.14, Pillow 13.0.0 y Tesseract 5.5.0 con inglés. Preparar los lotes según los informes de [memoria](number_worker_benchmark.md), [OCR liviano](number_light_ocr.md), [calidad de captura](invoice_capture_quality.md) y [reevaluación de recaptura](invoice_recapture_recheck.md). El protocolo se fijó en `700aad7` antes de leer el lote reservado.

```sh
prior=private/ml-v4/number-worker
light=private/ml-v4/light-ocr
quality=private/ml-v4/capture-quality
development=private/ml-v4/recapture-recheck/reserved
work_dir=private/ml-v4/number-edge
mkdir -p "$work_dir"

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.fatura_number_worker_cohort \
  --fatura "$prior/fatura-source" --output "$work_dir/reserved" \
  --exclude "$prior/fatura/manifest.json" --exclude "$light/reserved/manifest.json" \
  --exclude "$quality/reserved/manifest.json" --exclude "$development/manifest.json"

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_edge_benchmark \
  --development "$development" --reserved "$work_dir/reserved" \
  --previous "$prior/fatura" "$light/reserved" "$quality/reserved" \
  --output "$work_dir/results.json"
```

## Resultados

En desarrollo, la calibración fijó una distancia máxima de 2,5 píxeles canónicos y una proporción mínima de tinta al borde de 0,05. Bloqueó 22 de 41 prefijos truncados y conservó las 200 confirmaciones correctas.

| Regla, FATURA2 reservada | Prefijos bloqueados / truncados | Errores totales bloqueados / observados | Confirmaciones correctas perdidas |
| --- | ---: | ---: | ---: |
| Distancia de 5 px | 35/37 | 38/40 | 26/202 |
| Distancia y tinta | 25/37 | 28/40 | 0/202 |

La regla con tinta conservó las 26 confirmaciones cuya evidencia quedaba a cinco píxeles o menos del borde. Bloqueó 5 de 13 prefijos del recorte al 80 % y 20 de 24 del recorte al 94 %. Quedaron 12 prefijos confirmados. El veto sigue en evaluación. Las 440 ejecuciones reservadas cumplieron los límites y el p95 fue de 0,32 s. Pasaron 41 pruebas.

En las 280 capturas de los perfiles fotográficos, el aviso recalibrado detectó 86 de 139 casos sin lectura exacta y avisó en 1 de 141 legibles. Volver a aplicar el aviso tras la abstención dejó esas cifras sin cambios. Emitir el aviso directamente ante la evidencia de borde detectó 87 de 139 casos sin lectura exacta, con el mismo aviso innecesario. Los recortes dirigidos al campo se informan por separado. [Métricas y manifiesto](number_edge_guard.json)

El diagnóstico repitió los dos recortes dirigidos y examinó las cajas de los prefijos que pasaron el veto. Los 12 tenían menos de 5 % de tinta en el borde. Dos de las 12 cajas terminaban a más de cinco píxeles del borde. La señal de tinta detectó trazos que llegaban al límite del raster, con cobertura parcial de los truncamientos.

**Siguiente experimento.** Probar un estado de revisión para números cercanos al borde. Conservar el valor editable, pedir verificación explícita antes de tratarlo como confirmado y reservar el aviso de recaptura para evidencia fuerte o para una decisión del revisor. Medir en otro lote cuántos prefijos pasan sin verificación y cuántos números completos requieren intervención.
