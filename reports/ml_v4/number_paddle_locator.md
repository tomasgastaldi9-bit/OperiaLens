# Localización del número de factura con PaddleOCR

Se comparan dos localizadores sobre el mismo 42 % superior de la factura, ampliado 3×. Tesseract usa PSM 6. PaddleOCR usa sus modelos existentes de detección y reconocimiento móvil. Ambas rutas aplican la misma asociación de etiqueta y valor y confirman el resultado con Tesseract PSM 7 en el recorte localizado. La caja se proyecta al sistema de la página completa. Solo se evalúa esta ruta adicional cuando el extractor y el acuerdo de página se abstienen y falta una región utilizable.

La muestra toma las posiciones 9 a 16 de cada diseño en el orden por hash de ID posterior a los dos primeros ensayos. Así se obtienen 40 originales disjuntos de los 140 usados en los tres ensayos anteriores. Se comprueba separación por ID y hash de ráster. Cada original se evalúa también al 55 % en JPEG de calidad 35. [Fuente y licencia de Hyperbots](number_external.md)

Para una prueba local se requieren ocho aciertos nuevos con evidencia en las 40 copias degradadas, cero errores nuevos en ambas condiciones y conservación de las respuestas previas. Si pasa esa evaluación, la ruta en el worker deberá respetar el límite de 25 segundos por solicitud y las restricciones del proceso principal. Se mide arranque de Paddle, OCR de encabezado y confirmación.
