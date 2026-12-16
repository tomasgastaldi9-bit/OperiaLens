# Revisión del número ausente cuando se reconoce la etiqueta

El piloto optativo de `/review?numberEdgeReview=1` ahora distingue el campo vacío con etiqueta reconocida del campo vacío sin indicios suficientes. En el backend Python se habilita con `OPERIA_REVIEW_NUMBER_LABEL=1`. La regla usa los tokens del OCR existente de imágenes. Exige una sola etiqueta explícita del número, confianza de al menos 65 en los tokens de la etiqueta y ausencia de una orden de compra en la misma fila.

El aviso general orienta al revisor a buscar el número en el documento. El aviso de borde se usa cuando la etiqueta termina a cinco píxeles canónicos o menos del borde derecho, o cuando un token posterior con dígitos cumple esa distancia y muestra tinta en al menos el 5 % de las filas de su caja en la última columna del raster. El texto pide revisar el encuadre, con posibilidad de reemplazar la imagen. El extractor devuelve el campo vacío con su motivo de abstención. La corrección manual queda registrada en la revisión y se exige la verificación habitual antes de exportar.

## Medición

Se usan 40 facturas nuevas de [LedgerLens Synthetic Invoices](https://huggingface.co/datasets/Fawaz0ibra/ledgerlens-synthetic-invoices), en posiciones 51 a 60 del orden por hash en cada combinación de diseño y presencia de orden de compra. Se verifica disjunción de ID y hash con cinco lotes previos. Los perfiles son el original, la foto simulada con encuadre completo y dos recortes derechos, al 51 % y 74 % del ancho. Se reutilizan la perspectiva, sombra, reducción al 74 %, desenfoque y JPEG 68 del [ensayo fotográfico](number_edge_photo.md).

Se cuentan abstenciones y avisos usando el extractor logístico con OCR. Sobre cada abstención se mide, en una fase experimental aparte, si el número exacto aparece en su zona en Tesseract PSM 6 y si el respaldo de asociación y recorte PSM 7 lo confirma. Se exige valor exacto e IoU de al menos 0,35. Los aciertos y errores de esa fase se informan fuera de las decisiones del piloto. El recorte se determina proyectando la caja anotada a la captura. Los originales y las fotos de encuadre completo son los controles sin recorte del número. La fase experimental de encabezado y recorte comparte un límite de 25 s, con 1.536 MiB y 20 s de CPU como límite blando por proceso de OCR.

## Reproducir

Usar Python 3.12.14, Tesseract 5.5.0 con inglés, Node 24.22.3 y Chromium. Preparar el Parquet y los lotes anteriores como en el [informe fotográfico](number_edge_photo.md) y los informes que referencia. La lógica y los criterios se fijaron en el commit `c59b910`.

```sh
ledger=private/ml-v4/ledgerlens
recapture=private/ml-v4/local-recapture
rows=private/ml-v4/row-association
photo=private/ml-v4/edge-photo
work_dir=private/ml-v4/number-label
mkdir -p "$work_dir"

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.ledgerlens_number_cohort \
  --parquet "$ledger/test.parquet" --offset 50 --output "$work_dir/reserved"

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_label_review_benchmark \
  --reserved "$work_dir/reserved" --previous "$ledger/rendered" "$ledger/reserved" \
  "$recapture/reserved" "$rows/reserved" "$photo/reserved" --output "$work_dir/results.json"

cd web
npm run build
PLAYWRIGHT_CHROMIUM_EXECUTABLE=/usr/bin/chromium npm run test:e2e -- \
  tests/number-label-review.spec.ts tests/number-edge-review.spec.ts tests/review.spec.ts
```

## Resultados reservados

| Perfil | Campos vacíos / capturas | Avisos con etiqueta | Avisos de borde / números recortados | Lecturas exactas en su zona | Confirmaciones correctas en la fase experimental |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 40/40 | 38 | 0/0 | 38 | 37 |
| Foto con encuadre completo | 40/40 | 34 | 0/0 | 38 | 20 |
| Recorte derecho al 51 % | 40/40 | 20 | 17/40 | 0 | 0 |
| Recorte derecho al 74 % | 40/40 | 40 | 15/20 | 21 | 0 |
| Total | 160/160 | 132 | 32/60 | 97 | 57 |

El aviso de borde detectó el 53,3 % de los recortes del número, con cero avisos de borde cuando el número quedó dentro del encuadre. En las 80 capturas de control sin recorte se mostraron 72 indicaciones generales. Su frecuencia refleja que todos esos campos quedaron vacíos para el extractor principal. El aviso general orienta el llenado manual.

La fase experimental recuperó correctamente 57 números con evidencia, de los cuales 56 tenían aviso de etiqueta. No produjo confirmaciones incorrectas. Las 160 fases terminaron dentro del presupuesto, con p95 de 1,50 s. La recuperación pertenece al benchmark. El piloto solo explica el campo vacío. El ensayo de navegador verificó ambos mensajes con OCR real y la exportación con una corrección manual. Pasaron nueve pruebas de navegador, 53 pruebas Python, lint y build. [Métricas y manifiesto](number_label_review.json)

**Siguiente experimento.** Probar la segunda lectura como sugerencia editable cuando se reconoce la etiqueta y falta el valor. Medir la latencia total del worker, cuánto mejora la cobertura y si el valor se mantiene vacío ante recortes. Reservar un lote de otro generador y exigir cero sugerencias incorrectas nuevas antes de ampliar el piloto.
