# Fecha de emisión y vencimiento

El experimento conserva el extractor de producción y su modelo logístico congelado. Reproduce las ocho confusiones con el vencimiento observadas en el [benchmark de diseños](../invoice-layouts/README.md) y compara la selección original con una política que usa el rol de la fecha y conserva la caja del valor.

## Diagnóstico

En las ocho ejecuciones OCR, Tesseract leyó `Date of issue: 17/04/2026` y `Due date: 2026-05-17`. La fecha de emisión quedó fuera de las propuestas de campo en los ocho casos. El normalizador base acepta fechas ISO y el vencimiento era la única fecha en el conjunto de propuestas. En este fallo, reentrenar la selección del modelo dejaría fuera el mismo valor de emisión. Los ocho rastros incluyen las filas reconocidas, las cajas y las propuestas. [Resultados](metrics.json)

La variante interpreta una fecha ISO válida o una fecha con barras que solo tenga una interpretación válida cuando está junto a una etiqueta explícita de emisión. Si hay etiquetas de emisión en conflicto o una fecha ambigua, se abstiene. Cuando falta una etiqueta de emisión reconocida, conserva la selección original salvo que el valor y su caja coincidan con una fecha explícita de vencimiento, pago, entrega u orden. La comparación usa coincidencia exacta de valor y una intersección sobre unión de al menos 0,35 para considerar la evidencia localizada.

## Evaluación

| Muestra | Ejecuciones | Emisiones puntuables | Aciertos base | Aciertos con la variante | Errores base → variante |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reproducción de los errores | 8 | 8 | 0 | 8 | 8 → 0 |
| Diseños reservados | 32 | 20 | 0 | 12 | 0 → 0 |

Todos los aciertos nuevos tuvieron evidencia localizada. Las 32 ejecuciones reservadas corresponden a 16 PDF sintéticos de ocho diseños, cada uno por texto nativo y por OCR. La variante recuperó fechas cuando emisión y vencimiento estaban en la misma fila o el vencimiento aparecía arriba, y cuando coexistía una fecha de entrega. Se abstuvo en las 12 ejecuciones con emisión ambigua, contradictoria o ausente. Las ocho fechas puntuables restantes llevaban las etiquetas genéricas `Date` y `Tax point`; ambos métodos se abstuvieron. La base también se abstuvo en las demás ejecuciones reservadas, por lo que esta comparación no demuestra que se conserven aciertos previos en facturas externas.

**Decisión.** Priorizar la generación de candidatas asociadas con el rol de emisión. Esta etapa no reentrenó el modelo: la candidata faltaba en los ocho errores originales y el respaldo explícito corrigió todos ellos. La política queda en evaluación hasta probar etiquetas adicionales y diseños externos. El benchmark de diseños anteriores y el extractor servido se conservan.

## Reproducción

```sh
OMP_THREAD_LIMIT=1 uv run --locked --no-group research python -m operia.issue_date_benchmark --output private/issue-date.json
OMP_THREAD_LIMIT=1 uv run --locked --no-group research pytest -q tests/test_issue_date_benchmark.py tests/test_invoice_layout_benchmark.py tests/test_public_invoice_benchmark.py tests/test_real_invoice.py tests/test_serving.py
```

Se ejecutó el código de [0f85c1a](https://github.com/tomasgastaldi9-bit/OperiaLens/commit/0f85c1a7e4e325dcef4753cbff568feffe6ac43d) con el modelo servido `logistic`, Tesseract 5.5.0 y fixtures deterministas sin descargas. El resultado completo local incluye todas las predicciones y cajas. El JSON versionado incluye los agregados y los ocho rastros originales.
