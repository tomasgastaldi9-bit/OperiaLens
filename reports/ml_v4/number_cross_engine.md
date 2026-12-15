# Confirmación de número con dos motores de OCR

Comparamos Tesseract PSM 7 con el reconocedor inglés PP-OCRv5 Mobile de PaddleOCR. Ambos reciben el mismo recorte localizado por el OCR de encabezado existente. Se acepta la sugerencia si la lectura del recorte coincide exactamente con el valor normalizado del encabezado. Se mantienen las reglas previas de abstención y las cajas de evidencia. El comparador usa el reconocedor de Paddle sin ejecutar su detector de texto sobre el recorte.

El lote reserva los primeros ocho originales por hash de ID de cada diseño entre los documentos que no entraron en los dos ensayos anteriores. Contiene 40 originales y sus 40 copias degradadas. Se verifica la separación por ID y hash del ráster. Se usa el mismo JPEG al 55 % y calidad 35. [Procedencia y licencia de Hyperbots](number_external.md)

La prueba local requiere al menos ocho números adicionales correctos con evidencia en las 40 copias degradadas, cero errores nuevos en ambas condiciones y conservación de los aciertos previos. Se mide latencia de reconocimiento por recorte y arranque del proceso Paddle.
