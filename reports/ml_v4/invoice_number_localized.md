# Asociación de números de factura en español y portugués

El benchmark anterior leía el número en las 32 facturas sintéticas con número presente, pero no lo asignaba al campo correcto. El nuevo extractor reconoce etiquetas como «Número de factura», «Folio», «Número da fatura» y «Nº da nota fiscal». Usa la caja de cada palabra para asociar el valor escrito a la derecha o debajo del rótulo. Para asociar un valor distante a la derecha exige que una fila de fecha respalde la posición de la columna. [Línea de base](invoice_number_locales.md)

Las etiquetas locales de fecha, orden de compra y referencia aportan evidencia de campos competidores. El veto exige coincidencia de texto y superposición de sus cajas. Por ejemplo, cuando la orden y la factura tienen el mismo identificador, la caja de la factura sigue siendo válida. Las propuestas nuevas exigen un solo rótulo de número, una lectura con confianza suficiente y margen a la derecha. Las rutas de OCR de página y de relectura pueden usar los vetos. El objetivo de las etiquetas de fecha en esta etapa es proteger el campo de número.

## Diseños reservados

Se fijaron los diseños en `6c44471` y la versión evaluada en `42c28d1`, antes de consultar los resultados reservados. Se probaron 64 documentos en cuatro diseños nuevos, con 40 números presentes y 24 casos en los que corresponde dejar el campo vacío. Incluyen fechas en cuatro formatos, órdenes con el mismo identificador que la factura, múltiples etiquetas y un folio fiscal distinto del número de factura. Los 64 hashes de imagen se compararon con el conjunto anterior, usado para desarrollar la regla.

| Métrica | Regla anterior | Regla localizada |
| --- | ---: | ---: |
| Números correctos en español | 1/20 | 19/20 |
| Números correctos en portugués | 0/20 | 18/20 |
| Decisiones correctas totales | 25/64 | 61/64 |
| Sugerencias de la región de fecha | 0 | 0 |
| Sugerencias incorrectas nuevas | — | 0 |
| Decisiones correctas anteriores perdidas | — | 0 |

La versión anterior tampoco confundió fechas en los cuatro diseños nuevos. La compuerta que exige reproducir ese fallo se comprobó aparte con 48 imágenes nuevas generadas a partir de los diseños de desarrollo. Ese lote de fechas se fijó en `be42c08` antes de ejecutar el OCR. Las confusiones bajaron de 10 a 0 y los números correctos pasaron de 0 a 30 de 32. Los hashes de las imágenes de esta tanda son distintos de los otros dos lotes.

En los cuatro ejemplos públicos de Invopop y NFePHP, ambas versiones dejaron el campo vacío. Ya se había observado que el OCR de página no entregó el número exacto en tres de esos cuatro documentos. La siguiente medición debe comparar los paquetes de idioma y la relectura localizada en esos formatos. [Diagnóstico del OCR público](invoice_number_locales.md#ejemplos-públicos)

## Regresión del piloto

Los pilotos de LedgerLens y FATURA2 conservaron las 61 recuperaciones del informe anterior en 320 solicitudes, con cero propuestas nuevas incorrectas o en recortes del número. El mayor p95 por perfil del piloto fue de 3,65 s, medido mientras también se ejecutaban otras pruebas en el entorno. Pasaron 31 pruebas Python y 9 de navegador. [Métricas y manifiestos](invoice_number_localized.json)

## Reproducir

Usar Python 3.12.14, Pillow 13.0.0, Tesseract 5.5.0 con inglés y DejaVu Sans y Serif. La comparación usa el OCR normal del worker y alterna la regla localizada con el mismo OCR de página. Se exige texto exacto e IoU de al menos 0,35 con la caja anotada. Se exige mejora de números correctos en ambos idiomas, cero confusiones con fechas, cero sugerencias incorrectas nuevas y conservación de decisiones anteriores y otros campos. La tanda concentrada en fechas exige además que el fallo aparezca en la versión anterior.

```sh
out=private/ml-v4/number-localized-rule
mkdir -p "$out"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_localized_benchmark \
  --check --cohort previous --output "$out/development.json"

uv run --locked --no-group research python -m operia.number_localized_benchmark \
  --cohort reserved --output "$out/reserved.json"

uv run --locked --no-group research python -m operia.number_localized_benchmark \
  --check --cohort date_challenge --output "$out/date-challenge.json"

OPERIA_VERIFY_LEAN=1 uv run --isolated --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py tests/test_number_pilot_gate.py \
  tests/test_number_role_evidence.py tests/test_number_header_review.py tests/test_number_label_review.py
```

Para incluir los ejemplos públicos, preparar las imágenes con el [procedimiento anterior](invoice_number_locales.md#reproducir) y agregar `--public-manifest reports/ml_v4/invoice_number_locale_public.json --public-root private/ml-v4/number-locales/public` al comando reservado. Para repetir los dos pilotos públicos, usar `operia.number_pilot_benchmark --check` con los manifiestos congelados. [Procedimiento del piloto](invoice_number_pilot.md#reproducir-la-validaci%C3%B3n)
