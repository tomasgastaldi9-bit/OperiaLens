# Validación externa de número y fecha en FATURA2

Se formó una muestra de 42 facturas de [FATURA2-invoices](https://huggingface.co/datasets/mathieu1256/FATURA2-invoices), un corpus sintético externo a Operia Lens y distinto de Sparrow. La ficha del espejo de Mathieu1256 declara [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) y atribuye el corpus a Mahmoud Limam, Marwa Dhiaf y Yousri Kessentini. La ficha identifica [Zenodo 10371464](https://zenodo.org/records/10371464) como fuente original. El acceso directo a Zenodo devolvió HTTP 403. La revisión y licencia declarada del espejo se verificaron en Hugging Face. No se redistribuyen imágenes ni datos por factura.

Se fijó la revisión `bcbb2fbb3c4701b87f5659ecbfbc55ad695aac21` y se verificó el SHA-256 del Parquet de test. Se seleccionaron seis imágenes por cada una de las siete plantillas, ordenando los nombres dentro de cada plantilla por SHA-256 del nombre. La selección no depende del OCR ni del rendimiento. Las clases 3, 4 y 12 corresponden a fecha de emisión, vencimiento y número según sus textos anotados, cuya estructura comprueba el evaluador. Hay 24 imágenes con vencimiento anotado. Las seis de Template50 carecen de número anotado y sus eventuales predicciones se contabilizan aparte. Esta muestra mide transferencia a plantillas externas sintéticas, por la ruta de imagen y OCR.

## Comparación

Se ejecutó el extractor completo de producción con el modelo logístico congelado. La variante para el número añade un valor solo si el extractor se abstuvo y la variante de fecha usa la política explícita de [emisión y vencimiento](../issue-date/README.md). Ambas políticas se congelaron antes de medir el lote. Los valores de referencia y sus cajas se usan únicamente para puntuar.

| Campo | Anotados | Valor visible en OCR dentro de su región | Candidata exacta en esa región | Aciertos base / variante | Aciertos nuevos / perdidos | Errores nuevos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Número | 36 | 11 | 11 | 0 / 0 | 0 / 0 | 0 |
| Fecha de emisión | 42 | 20 | 0 | 0 / 0 | 0 / 0 | 0 |

Ambas políticas se abstuvieron en los 78 campos anotados. La detección literal de OCR ignora mayúsculas y exige que los tokens estén dentro de la región anotada. Las cajas del corpus abarcan la etiqueta y el valor, por lo que se considera localizado un acierto cuando al menos el 80 % del área de la evidencia cae dentro de esa región. Esta medida verifica pertenencia a la fila, con menor resolución que una comparación contra caja exclusiva del valor. Hubo cero aciertos localizados porque no se emitieron predicciones. [Métricas por plantilla y manifiesto](metrics.json)

## Decisión

- **Número.** Mantenerlo en evaluación. El extractor propuso 11 números exactos con evidencia en la región correcta y se abstuvo en todos. Las etiquetas del corpus incluyen `INVOICE #`, `INVOICE ID` e `Invoice number` sin dos puntos. Probar primero la asociación con esas etiquetas en una muestra de desarrollo distinta antes de valorar un reentrenamiento.
- **Fecha de emisión.** Mantenerla en evaluación. Las referencias usan `DD-Mon-YYYY`, que la política congelada no normaliza. Tampoco hay candidatas exactas entre las propuestas de producción. Probar primero el soporte para meses abreviados y las etiquetas `Date` e `Invoice Date`, con una verificación explícita frente a `Due Date`. Un conjunto donde la base devuelve fechas correctas sigue siendo necesario para medir pérdidas.

No se incorporaron las reglas al flujo de revisión. El lote de FATURA2 queda como evaluación ya vista y cualquier adaptación requiere nuevos documentos o plantillas reservadas para comprobar generalización.

## Reproducir

```sh
OMP_THREAD_LIMIT=1 uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.external_header_benchmark
OMP_THREAD_LIMIT=1 uv run --locked --no-group research pytest -q tests/test_external_header_benchmark.py tests/test_issue_date_benchmark.py tests/test_invoice_layout_benchmark.py tests/test_public_invoice_benchmark.py tests/test_real_invoice.py tests/test_serving.py
```

La ejecución usó [dce09bb](https://github.com/tomasgastaldi9-bit/OperiaLens/commit/dce09bb36e7415a95e483fa81a12e18cadf9a35c), Tesseract 5.5.0 y DuckDB 1.4.3. El comando descarga y verifica el Parquet y guarda el informe y las predicciones bajo `private/fatura2/`. El archivo publicado contiene agregados y el manifiesto de nombres y hashes. Pasaron 30 pruebas.
