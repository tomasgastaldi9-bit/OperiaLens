# Etapa 1 · Evaluación precliente sobre facturas públicas

El flujo que se busca validar es revisar facturas de compra y corregir sus valores antes de exportarlas. La referencia técnica son las reglas geométricas usadas por el motor de revisión actual, con el mismo preprocesamiento y la misma configuración de Tesseract. El experimento evalúa la selección por reglas, una parte del motor de producción que también usa un modelo para cubrir abstenciones.

## Fuente y particiones

[Sparrow Invoice Dataset](https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1) distribuye imágenes etiquetadas por Katana ML. Su ficha indica licencia MIT y atribuye las imágenes a [Samples of electronic invoices, versión 2](https://doi.org/10.17632/tnj49gpmtz.2), de Marek Kozłowski y Paweł Weichbroth. El espejo se pudo descargar sin cuenta. El acceso directo al catálogo original y a DataCite devolvió HTTP 403 en este entorno. La licencia e historia del espejo se verificaron en su ficha. Quedaron pendientes los permisos del original y confirmar si las imágenes representan transacciones reales. El repositorio publica código y resultados agregados. Los documentos y los valores de referencia y extraídos se escriben en un directorio local ignorado por Git.

Se conservan las particiones públicas `validation` (desarrollo) y `test` (evaluación), con bytes fijados por revisión de Hugging Face y SHA-256. Se comprueba que ningún identificador fiscal de proveedor, texto normalizado del vendedor o hash exacto de imagen cruce la frontera entre ambas. El corpus carece de identificadores de plantilla y el formato de resumen fue visible en desarrollo. Los resultados miden transferencia a proveedores de la partición reservada dentro del corpus. La generalización a nuevas plantillas o escaneos de clientes sigue pendiente.

Los siete campos se exportan al CSV. Se puntúan el número de factura, las fechas cuya interpretación día/mes es inequívoca y los tres importes. El proveedor de referencia mezcla nombre y domicilio. Los importes usan un símbolo que por sí solo no distingue la moneda ISO. Proveedor, moneda y fechas ambiguas quedan fuera de los denominadores. También se excluyen referencias sin estructura utilizable o sin clave de proveedor. La evaluación verifica valores y conserva diagnósticos de candidatos. El corpus carece de cajas de referencia para puntuar evidencia espacial.

## Intervención y métricas

En desarrollo, la fila `Total` mostraba tres importes sin etiquetas de campo individuales. Se probó reutilizar el OCR actual y asignar la fila explícita de izquierda a derecha a subtotal, impuesto y total. La asignación requiere exactamente tres importes con coma decimal, una única combinación consistente y la igualdad exacta subtotal + impuesto = total. Ante falta de coincidencia, inconsistencia o conflicto entre filas, la variante devuelve las reglas base. Cuando la fila sí califica, reemplaza los tres importes juntos. La variante vive en el benchmark.

La cobertura es la proporción de campos con referencia que reciben un valor. La precisión mide aciertos sobre las predicciones en esos campos y el recall mide aciertos sobre las referencias. Un valor incorrecto cuenta como predicción y deja la referencia sin recuperar. Los diagnósticos distinguen entre valor ausente en las propuestas, filtrado por reglas y selección posterior. La falta de candidato puede deberse a OCR, normalización o segmentación en candidatos. Se requiere inspeccionar los documentos para distinguir esas causas.

## Reproducir

Instalar Tesseract con datos de inglés y ejecutar desde la raíz. Los Parquet se descargan y validan por hash si el directorio está vacío. El CSV incluye una fila por documento y campo, la referencia, las dos predicciones y el diagnóstico de las reglas. El archivo JSON resume ambas particiones.

```sh
uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.public_invoice_benchmark
uv run --locked --no-group research pytest -q tests/test_public_invoice_benchmark.py tests/test_real_invoice.py tests/test_serving.py
```

La configuración OCR está en [ocr.json](../session13/ocr.json). La ejecución inicial usó [d29d904](https://github.com/tomasgastaldi9-bit/OperiaLens/commit/d29d904f3c581204a4117d2289e4b5ec6e49e12d). No interviene aleatoriedad en la selección de documentos.

## Resultado

| Partición | Documentos | Campos puntuables | Reglas, aciertos | Fila reconciliada, aciertos | Cobertura y recall de la variante |
| --- | ---: | ---: | ---: | ---: | ---: |
| Desarrollo | 48 | 218 | 0 | 144 | 66,06 % |
| Evaluación | 26 | 119 | 0 | 77 | 64,71 % |

Se excluyeron dos documentos de desarrollo con estructura de anotación incompatible. Entre ambas particiones se observaron 73 identificadores fiscales distintos y ningún cruce por clave de vendedor ni por hash de imagen. En evaluación hubo 26 subtotales, 26 impuestos y 25 totales puntuables. Los 77 coincidieron. Las otras 42 referencias puntuables eran 26 números de factura y 16 fechas. Ninguna de las dos variantes recuperó esos campos. Las reglas se abstuvieron en los 119 campos puntuables. Su precisión queda indefinida por ausencia de predicciones y el JSON la representa como cero, siguiendo la convención del proyecto. La precisión observada de la variante fue 77/77 en los campos puntuables donde emitió un valor. El detalle por campo y los conteos están en [metrics.json](metrics.json).

En desarrollo hubo 149 valores exactos propuestos pero filtrados, frente a 69 sin candidato exacto. En evaluación hubo 72 y 47, respectivamente. La evidencia favorece probar reglas que entiendan la estructura de tablas antes de cambiar de OCR para este formato. El siguiente fallo concreto que queda por investigar es la asociación de número y fecha con las etiquetas `Invoice no` y `Date of issue`. La fila reconciliada queda como experimento reproducible. Para promoverla al motor de producción haría falta repetir la evaluación con plantillas que usen otros órdenes de columnas y con facturas que incluyan descuentos o retenciones. Este corpus no permite estimar demanda comercial ni tiempo de revisión.
