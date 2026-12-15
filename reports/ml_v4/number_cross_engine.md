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

## Resultados

| Lote reservado | Acuerdo de página, aciertos con evidencia | Encabezado confirmado por Tesseract | Encabezado confirmado por PaddleOCR |
| --- | ---: | ---: | ---: |
| 40 originales | 23 | 23 | 24 |
| 40 copias degradadas | 0 | 1 | 2 |

En las copias degradadas, Tesseract confirmó dos números incorrectos. PaddleOCR rechazó ambos y conservó el acierto de Tesseract. También confirmó un número correcto que Tesseract había rechazado. La variante con PaddleOCR conservó todas las respuestas anteriores, agregó cero errores y tuvo cero confusiones nuevas con órdenes de compra. En las copias degradadas, solo seis encabezados produjeron un número para recortar y dos de esos candidatos tenían el valor y la caja correctos. [Resultados y manifiesto](number_cross_engine.json)

La mediana de reconocimiento por recorte degradado fue de 105 ms para Tesseract y 75 ms para PaddleOCR en seis recortes. La inicialización del reconocedor Paddle tomó 85 ms dentro del proceso, con la importación de Python y las bibliotecas fuera de ese cronómetro. Los tiempos de los reconocedores se midieron en etapas distintas de la ejecución. El tiempo de recorte no representa la latencia de la ruta completa.

**Decisión.** Mantener esta variante en evaluación. Se confirmaron dos aciertos degradados frente al mínimo acordado de ocho. El siguiente experimento es probar PaddleOCR como localizador de etiquetas y valores desde el encabezado y medir cuántas regiones correctas aporta antes de confirmar. Se necesita un lote nuevo reservado y el mismo criterio de errores y aciertos.

La ejecución usó Chromium 156, Tesseract 5.5.0 y PaddleOCR 3.8.0 con PaddlePaddle 3.3.1. Pasaron 16 pruebas, incluidas conservación de respuestas previas, rechazo de discrepancias y proyección de evidencia.

```sh
OMP_THREAD_LIMIT=1 uv run --locked --no-group research --with 'xgboost-cpu==3.4.1' pytest -q \
  tests/test_number_cross_engine_benchmark.py tests/test_number_header_reread.py \
  tests/test_number_agreement_serving.py tests/test_serving.py
```
