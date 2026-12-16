# Asociación del número con apoyo de la fila de fecha

El [ensayo de recaptura](invoice_local_recapture.md) mostró que Tesseract leyó el número exacto en los 20 originales del diseño A de LedgerLens y la asociación del encabezado se abstuvo en todos. El diagnóstico reproduce la geometría correcta entre etiqueta y número. En esa fila, el modelo inglés de Tesseract atribuye dígitos espurios a fragmentos de la etiqueta bilingüe del extremo derecho. La regla de columnas veta cualquier dígito en esa celda.

La variante se ejecuta solo cuando los localizadores anteriores se abstienen. Conserva la etiqueta inequívoca, la separación en tres celdas y la superposición vertical de la regla anterior. Admite fragmentos con dígitos en la celda derecha cuando hay dos o más tokens, los que contienen dígitos tienen letras y puntuación, contienen hasta dos dígitos y su confianza OCR es menor que 80. Un identificador completo, una orden de compra reconocible y los fragmentos numéricos solos provocan abstención. Un código de orden con prefijo leído como `P0-` o `P0/` tampoco puede ocupar la celda del número de factura.

La variante exige una etiqueta de fecha de emisión o de factura en una fila inferior situada a no más de seis alturas de la etiqueta del número. La etiqueta inferior debe empezar dentro de dos alturas del inicio de la superior. Los centros de los datos deben quedar dentro de dos alturas en el eje horizontal. Se usa la forma de la fecha para corroborar la columna. El nombre del diseño, el valor real y la caja anotada se usan al evaluar, fuera de la decisión. El candidato pasa por lectura Tesseract PSM 7 sobre un recorte y debe coincidir como palabra completa, con su caja dentro de la propuesta.

## Evaluación

El ajuste se hizo sobre los 40 originales ya usados en el ensayo de recaptura. El lote reservado toma las posiciones 31 a 40 del orden por hash de índice en cada combinación de diseño A/B y presencia de orden de compra. El benchmark verifica que los 40 originales no compartan ID ni bytes con los 120 de los tres lotes previos de [LedgerLens](https://huggingface.co/datasets/Fawaz0ibra/ledgerlens-synthetic-invoices). Se evalúan originales y copias al 55 % en JPEG 35. Una confirmación correcta exige valor exacto e IoU de al menos 0,35 con la caja anotada.

En el lote reservado se reporta el encabezado aislado y el subconjunto elegible según el extractor y el acuerdo de página. La ruta adicional es elegible cuando no hay una respuesta ni una región de evidencia utilizable. Las respuestas del extractor, del acuerdo y de los localizadores previos conservan precedencia. El criterio pide al menos ocho confirmaciones correctas nuevas en degradadas elegibles y cero errores nuevos. La fase aislada de encabezado comparte 25 s de reloj, con 1.536 MiB de espacio de direcciones y 20 s de CPU como límite blando por invocación de OCR. El tiempo de la extracción primaria se mide fuera de esa fase.

## Reproducir

Usar Python 3.12.14, Pillow 13.0.0 y Tesseract 5.5.0 con inglés. Preparar el Parquet y los lotes previos como en los informes [por columnas](number_column_locator.md) y [de recaptura](invoice_local_recapture.md). El código se congeló en `efe27e5` antes de leer el lote reservado.

```sh
ledger=private/ml-v4/ledgerlens
diagnosis=private/ml-v4/local-recapture/reserved
work_dir=private/ml-v4/row-association
mkdir -p "$work_dir"

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.ledgerlens_number_cohort \
  --parquet "$ledger/test.parquet" --offset 30 --output "$work_dir/reserved"

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_aligned_row_benchmark \
  --directory "$diagnosis" --previous "$ledger/rendered" "$ledger/reserved" \
  --output "$work_dir/development.json"

uv run --locked --no-group research python -m operia.number_aligned_row_benchmark \
  --directory "$work_dir/reserved" --previous "$ledger/rendered" "$ledger/reserved" "$diagnosis" \
  --page-gate --output "$work_dir/reserved.json"
```

## Resultados

El diagnóstico confirmó el veto por dígitos en la celda derecha en las 20 capturas originales del diseño A con lectura exacta. El ajuste recuperó esas 20. En el conjunto completo de desarrollo agregó 33 confirmaciones correctas en originales y 19 en degradadas, con cero errores nuevos y las confirmaciones previas conservadas.

| Lote reservado | Lecturas exactas | Confirmaciones previas conservadas | Confirmaciones correctas nuevas | Errores nuevos | p95 de encabezado y recorte |
| --- | ---: | ---: | ---: | ---: | ---: |
| Originales | 37/40 | 8 | 28 | 0 | 1,12 s |
| Degradadas | 37/40 | 8 | 19 | 0 | 0,73 s |

Las 80 capturas quedaron elegibles bajo el filtro del extractor y del acuerdo de página. La ruta combinada confirmó correctamente 36 números originales y 27 degradados. En las degradadas del diseño A se agregaron 19 confirmaciones y se conservó la previa, para un total de 20/20. En el diseño B degradado se conservó el resultado anterior. Una candidata degradada sin el valor y la caja correctos quedó fuera al exigir confirmación.

En las facturas con orden de compra hubo 12 aciertos nuevos en originales y nueve en degradadas. No se observaron confusiones con el número de orden. Las 80 fases aisladas cumplieron sus límites. Pasaron 36 pruebas. Los resultados son de dos diseños sintéticos del mismo generador y la variante sigue en evaluación. [Métricas reproducibles](number_aligned_row.json)

**Siguiente experimento.** Volver a medir el aviso de recaptura con esta asociación, sobre originales, desenfoques y recortes de documentos renovados. Incluir otro generador para verificar transferencia. Antes de una prueba en la app, exigir un máximo del 10 % de avisos innecesarios, detección de la mayoría de las capturas sin lectura exacta y cero confirmaciones incorrectas nuevas.
