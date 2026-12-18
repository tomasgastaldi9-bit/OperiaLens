# Piloto de segunda lectura para números de factura

## Resultado técnico

La recuperación optativa quedó disponible en el worker Python mediante `OPERIA_REVIEW_NUMBER_HEADER=1`. La etiqueta de número se comprueba después del extractor y del acuerdo de página. Ante abstención con una etiqueta fiable, el worker lee el encabezado con Tesseract PSM 6, asocia la caja y exige coincidencia de palabra en un recorte PSM 7. La propuesta tiene una caja de evidencia y queda editable con estado de revisión obligatoria.

La ruta se abstiene ante señales de borde en la etiqueta, falta de corroboración, errores de lectura o proximidad de la caja candidata o confirmada a diez píxeles canónicos del margen derecho. El respaldo dispone de hasta cinco segundos de reloj compartidos entre las dos lecturas y termina antes de los 22 segundos de extracción. La llamada del servicio mantiene su máximo de 25 segundos. Las respuestas previas conservan precedencia.

## Validación reservada

Se congeló el protocolo en `fe80852`. Se usaron 40 originales de LedgerLens, posiciones 61 a 70 por estrato, y 40 originales de FATURA2 ajenos por ID y hash a los lotes del roadmap anterior. Cada original se midió una vez completo y una vez en un recorte derecho. Hubo 160 capturas, emparejadas con y sin respaldo. El benchmark usó solicitudes reales de la API en dos workers con el modelo logístico congelado y sin acuerdo de página adicional. LedgerLens se puntuó con texto exacto e IoU de 0,35. FATURA2 se puntuó con texto exacto y al menos 80 % del área de la caja dentro de la fila anotada.

| Fuente y variante | Nuevos aciertos | Nuevas sugerencias incorrectas | p95 sin respaldo | p95 con respaldo |
| --- | ---: | ---: | ---: | ---: |
| LedgerLens original | 38/40 | 0 | 1,95 s | 2,21 s |
| LedgerLens con recorte derecho | 0/40 | 0 | 1,44 s | 1,29 s |
| FATURA2 original | 20/40 | 0 | 0,47 s | 0,79 s |
| FATURA2 con recorte derecho | 3/40 | 0 | 0,43 s | 0,62 s |

En total hubo 61 sugerencias correctas adicionales, cero sugerencias incorrectas nuevas, cero nuevas sugerencias en las 50 capturas con la región del número cortada y cero cambios a respuestas previas u otros campos. Las tres recuperaciones del perfil recortado de FATURA2 correspondieron a números que quedaron completos dentro del encuadre. Las 320 solicitudes emparejadas respondieron correctamente y cumplieron el límite. Pasaron 25 pruebas Python, ocho de navegador, lint y build. La prueba de navegador usó el worker real y verificó la edición, la evidencia y la exportación firmada con valores original y revisado. [Métricas y manifiestos](invoice_number_pilot.json)

## Preparar el ejercicio

La prueba sintética contiene 12 imágenes de dos grupos, referencias separadas e instrucciones para comparar corrección y tiempo de revisión. La medición técnica justifica un piloto optativo. La tasa de corrección y el tiempo de un revisor humano quedan por medir antes de ampliar el uso. [Roadmap](invoice_number_pilot_roadmap.md)

```sh
uv run --locked --no-group research python -m operia.number_pilot_cases --output private/number-pilot/casos
```

## Reproducir la validación

Preparar ambos Parquet y las cohortes previas con los informes [de etiqueta](number_label_review.md), [de fotografía](number_edge_photo.md) y [de revisión al borde](number_edge_review.md). Ejecutar con Python 3.12.14 y Tesseract 5.5.0 con inglés. Las cohortes y los pesos usados se registran en las métricas y en el registro de la versión de servicio del repositorio.

```sh
work_dir=private/ml-v4
pilot_dir="$work_dir/number-pilot"
ledger="$work_dir/ledgerlens"
mkdir -p "$pilot_dir"

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.ledgerlens_number_cohort \
  --parquet "$ledger/test.parquet" --offset 60 --output "$pilot_dir/ledger"

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.fatura_number_worker_cohort \
  --fatura "$work_dir/number-worker/fatura-source" --output "$pilot_dir/fatura" \
  --exclude "$work_dir/number-worker/fatura/manifest.json" --exclude "$work_dir/light-ocr/reserved/manifest.json" \
  --exclude "$work_dir/capture-quality/reserved/manifest.json" --exclude "$work_dir/recapture-recheck/reserved/manifest.json" \
  --exclude "$work_dir/number-edge/reserved/manifest.json" --exclude "$work_dir/edge-review/reserved/manifest.json"

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_pilot_benchmark \
  --source ledger --directory "$pilot_dir/ledger" --previous "$ledger/rendered" "$ledger/reserved" \
  "$work_dir/local-recapture/reserved" "$work_dir/row-association/reserved" "$work_dir/edge-photo/reserved" \
  "$work_dir/number-label/reserved" --output "$pilot_dir/ledger.json"

uv run --locked --no-group research python -m operia.number_pilot_benchmark \
  --source fatura --directory "$pilot_dir/fatura" --previous "$work_dir/number-worker/fatura" \
  "$work_dir/light-ocr/reserved" "$work_dir/capture-quality/reserved" "$work_dir/recapture-recheck/reserved" \
  "$work_dir/number-edge/reserved" "$work_dir/edge-review/reserved" --output "$pilot_dir/fatura.json"

cd web
npm run build
PLAYWRIGHT_CHROMIUM_EXECUTABLE=/usr/bin/chromium npm run test:e2e -- tests/number-label-review.spec.ts tests/review.spec.ts
```
