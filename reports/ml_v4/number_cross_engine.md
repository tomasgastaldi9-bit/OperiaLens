# Confirmación de número con dos motores de OCR

Comparamos Tesseract PSM 7 con el reconocedor inglés PP-OCRv5 Mobile de PaddleOCR. Ambos reciben el mismo recorte localizado por el OCR de encabezado existente. Se acepta la sugerencia si la lectura del recorte coincide exactamente con el valor normalizado del encabezado. Se mantienen las reglas previas de abstención y las cajas de evidencia. El comparador usa el reconocedor de Paddle sin ejecutar su detector de texto sobre el recorte.

El lote reserva los primeros ocho originales por hash de ID de cada diseño entre los documentos que no entraron en los dos ensayos anteriores. Contiene 40 originales y sus 40 copias degradadas. Se verifica la separación por ID y hash del ráster. Se usa el mismo JPEG al 55 % y calidad 35. [Procedencia y licencia de Hyperbots](number_external.md)

La prueba local requiere al menos ocho números adicionales correctos con evidencia en las 40 copias degradadas, cero errores nuevos en ambas condiciones y conservación de los aciertos previos. Se mide latencia de reconocimiento por recorte y arranque del proceso Paddle.

## Reproducir

Con los originales de los dos lotes anteriores preparados como indica [el ensayo de encabezado](number_header.md), ejecutar desde la raíz.

```sh
work_dir=private/ml-v4/hyperbots
uv sync --project runtimes/paddle --locked
uv run --locked --no-group research python -m operia.recovery_experiment --preflight
node reports/ml_v4/render_hyperbots.mjs "$work_dir/source.jsonl" "$work_dir/confirmation" confirmation
OMP_THREAD_LIMIT=1 uv run --locked --no-group research python -m operia.number_cross_engine_benchmark \
  --directory "$work_dir/confirmation" --development "$work_dir/rendered" \
  --reserved "$work_dir/reserved" --output "$work_dir/cross-engine.json"
```
