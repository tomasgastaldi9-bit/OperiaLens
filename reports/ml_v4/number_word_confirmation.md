# Confirmación del número de factura por palabra

Se compara la confirmación actual de línea completa con una variante que también acepta un token completo. Ambas comparten localización PaddleOCR y la misma lectura Tesseract PSM 7 de cada recorte. La variante conserva las confirmaciones aceptadas y añade una sugerencia solo si el último token coincide exactamente con el candidato, los tokens anteriores son una etiqueta de factura admitida y la caja del token queda al menos en un 80 % dentro del candidato de PaddleOCR. Se proyecta la caja de la palabra a la página. Una etiqueta de orden de compra, un identificador competidor o un valor parcial dejan la sugerencia vacía.

La comprobación previa usa los 14 recortes degradados guardados por el experimento de margen. Verifica el reconocimiento por palabra con sus salidas originales. La evaluación de localización y de proyección se ejecuta en un corpus externo nuevo.

## Lote reservado y criterio

Se usa [LedgerLens Synthetic Invoices](https://huggingface.co/datasets/Fawaz0ibra/ledgerlens-synthetic-invoices), revisión `68380c7fc2c5257b40d4b6f2013f0626b11d45f9`, licencia Apache-2.0, generado por el proyecto LedgerLens con semilla 20261122. Los documentos son sintéticos bilingües en árabe e inglés. Se seleccionan solo registros sin anomalía del Parquet de prueba. Se toman diez por combinación de diseño (A o B) y presencia de orden de compra, ordenados por el hash SHA-256 del índice. Las referencias incluyen número, orden cuando existe y cajas publicadas por el generador. Se comprueba que no se repitan hashes de imagen dentro de la muestra ni con Hyperbots.

Los 40 originales tienen copias degradadas al 55 % y JPEG calidad 35. El modelo de Tesseract sigue usando inglés. Se comparan los aciertos con evidencia y errores contra extractor, acuerdo de página y confirmación de línea completa. El criterio para considerar una prueba local sigue siendo al menos ocho aciertos degradados nuevos respecto de la línea completa, cero errores nuevos y conservación de los aciertos previos. El paso a una prueba del servicio también requiere respetar los límites del worker documentados en el ensayo de localización.
