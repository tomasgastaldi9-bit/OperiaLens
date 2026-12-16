# Revisión de números de factura cerca del borde

El [ensayo de abstención](number_edge_guard.md) bloqueó 25 de 37 prefijos truncados con tinta al borde. Un veto por distancia descartó 26 números completos. Este piloto conserva la propuesta y añade una indicación de revisión en la pantalla existente. Se activa en `/review?numberEdgeReview=1`.

Cuando el resultado corresponde a una imagen y la caja del número está a diez píxeles canónicos o menos del borde derecho, la fila muestra `Check for cutoff` junto al valor editable. La indicación pide comprobar que el número esté completo, corregirlo o borrar el valor si no se puede verificar. La vista de evidencia sigue usando la caja original. Verificar el campo resuelve el estado de la fila. Modificarlo vuelve a requerir su verificación y la confirmación de los siete campos. El exportador conserva la extracción original y la revisión por separado. La firma y los contratos de JSON y CSV son los del flujo existente. La indicación depende de la caja entregada por el extractor y del estado de revisión de la interfaz.

## Medición

El benchmark usa 40 documentos nuevos de FATURA2 en cinco plantillas y 11 perfiles por documento, los siete perfiles fotográficos y los cuatro recortes dirigidos del ensayo previo. Se comprueba que no compartan IDs ni bytes con los cinco lotes recientes y se verifican las exclusiones históricas al materializar. Se compara la cobertura de la nueva distancia de diez píxeles con una indicación a cinco píxeles. El umbral de diez píxeles se eligió para explorar la cobertura más allá del límite previo. Se fijó antes de evaluar.

La matriz de 440 capturas evalúa propuestas confirmadas mediante la ruta experimental de encabezado y recorte. La prueba del navegador usa el extractor servido y la exportación real con una imagen sintética independiente. Los totales del benchmark estiman qué números recibirían la indicación específica. La revisión obligatoria habitual se aplica a todos los valores. La prueba mide la lógica de interfaz y acota el número de intervenciones potenciales. El tiempo y la precisión de un revisor quedan pendientes de medición.

## Reproducir

Usar Python 3.12.14, Pillow 13.0.0 y Tesseract 5.5.0 con inglés para el benchmark. Preparar el Parquet y los lotes previos como en el [ensayo de borde](number_edge_guard.md). El protocolo y las distancias se fijaron en el commit `3d4f3d7`.

```sh
prior=private/ml-v4/number-worker
light=private/ml-v4/light-ocr
quality=private/ml-v4/capture-quality
recheck=private/ml-v4/recapture-recheck
edge=private/ml-v4/number-edge
work_dir=private/ml-v4/edge-review
mkdir -p "$work_dir"

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.fatura_number_worker_cohort \
  --fatura "$prior/fatura-source" --output "$work_dir/reserved" \
  --exclude "$prior/fatura/manifest.json" --exclude "$light/reserved/manifest.json" \
  --exclude "$quality/reserved/manifest.json" --exclude "$recheck/reserved/manifest.json" \
  --exclude "$edge/reserved/manifest.json"

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_edge_review_benchmark \
  --reserved "$work_dir/reserved" --previous "$prior/fatura" "$light/reserved" \
  "$quality/reserved" "$recheck/reserved" "$edge/reserved" --output "$work_dir/results.json"

cd web
npm run build
PLAYWRIGHT_CHROMIUM_EXECUTABLE=/usr/bin/chromium npm run test:e2e -- tests/number-edge-review.spec.ts tests/review.spec.ts
```

## Resultados reservados

| Distancia canónica | Prefijos con indicación / truncados | Prefijos sin indicación específica | Números correctos con indicación / correctos |
| --- | ---: | ---: | ---: |
| 5 px | 45/47 | 2 | 25/194 |
| 10 px | 46/47 | 1 | 58/194 |

La indicación de diez píxeles marcó 107 propuestas, de las cuales 49 eran incorrectas y 58 correctas. Pasar de cinco a diez píxeles agregó un aviso útil sobre un truncamiento y 33 sobre números completos. En los 40 originales no se marcó ningún número correcto. Las 58 indicaciones sobre números correctos se concentraron en los dos perfiles construidos para colocar el número completo cerca del borde. Un prefijo del recorte al 80 % quedó fuera de la indicación específica y siguió sujeto a la revisión habitual.

Las 440 fases aisladas de OCR y confirmación terminaron dentro del presupuesto, con p95 de 0,57 s. No se retiraron propuestas ni se habilitó exportación automática. La prueba de navegador usó una imagen real de prueba, OCR servido y exportación firmada. Verificó que una propuesta junto al margen siga editable, que el servidor rechace un campo sin verificar y que editar restablezca la verificación antes de un nuevo export. Pasaron siete pruebas de navegador, 41 pruebas Python y el build de producción. [Métricas y manifiesto](number_edge_review.json)

**Siguiente experimento.** Tomar cinco píxeles como candidato para el próximo piloto y reservar capturas con recortes y márgenes naturales de otro generador. Medir la cobertura de truncamientos y cuántas veces la indicación cambia la corrección que hace un revisor o el tiempo que le lleva. Mantener la verificación habitual y el valor editable durante la prueba.
