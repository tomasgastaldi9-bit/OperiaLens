# Recuperación del número desde el encabezado

Los 60 originales de Hyperbots estudiados anteriormente y sus copias degradadas se usan para diagnóstico. El lote reservado toma los cuatro originales siguientes en cada uno de los diez estratos del orden publicado (diseño y presencia de orden de compra). Hay 40 originales distintos y cada uno se evalúa original y con la misma degradación JPEG. El código verifica que no se repitan identificadores ni rásteres del lote de diagnóstico. La revisión, licencia y procedencia se documentan en el [estudio de Hyperbots](number_external.md).

La variante se activa ante una abstención y falta de un valor utilizable en el conjunto de candidatos anclados de página. Lee el 42 % superior de la página a escala 3× con Tesseract PSM 6. Reutiliza la asociación por etiqueta de número y exige confirmación mediante PSM 7 sobre el valor localizado. La caja se proyecta al sistema de coordenadas de la página completa.

El criterio predefinido para una prueba local exige al menos ocho números adicionales correctos con evidencia en las 40 copias degradadas reservadas, cero errores nuevos de valor o evidencia en ambas condiciones, y que las respuestas previas se conserven. Se informan también las confusiones con órdenes de compra y la latencia de la ruta adicional.

## Reproducir

Con las dependencias web instaladas, Chromium y Tesseract 5.5.0 con datos de inglés, ejecutar desde la raíz. El generador verifica el SHA-256 de la fuente.

```sh
work_dir=private/ml-v4/hyperbots
mkdir -p "$work_dir"
curl -fLsS 'https://huggingface.co/datasets/hyperbots-inc/synthetic-invoice-extraction/resolve/d896aa34de210ab5ccd2d2730d417254e8926763/data/test.jsonl' -o "$work_dir/source.jsonl"
node reports/ml_v4/render_hyperbots.mjs "$work_dir/source.jsonl" "$work_dir/rendered"
node reports/ml_v4/render_hyperbots.mjs "$work_dir/source.jsonl" "$work_dir/reserved" reserved
OMP_THREAD_LIMIT=1 uv run --locked --no-group research python -m operia.number_header_benchmark \
  --development "$work_dir/rendered" --reserved "$work_dir/reserved" --output "$work_dir/header-results.json"
```

## Resultados

| Lote | Capturas | Aciertos con evidencia, base | Con acuerdo de página | Con encabezado | Errores nuevos del encabezado |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diagnóstico, degradadas | 60 | 0 | 0 | 10 | 3 |
| Reservado, originales | 40 | 2 | 21 | 26 | 0 |
| Reservado, degradadas | 40 | 0 | 0 | 7 | 1 |

En diagnóstico, la base se abstuvo en 59 de 60 copias. En las 59 abstenciones, los tokens de página no incluían una etiqueta que coincidiera con el patrón de número de factura. La restante era una respuesta incorrecta de la base. Esto ubica el primer fallo observado antes de la validación de recortes. El diagnóstico describe la salida de OCR y el patrón disponible. El conteo por sí solo no distingue una etiqueta ilegible de una variación de texto que el patrón no reconoce.

En el lote degradado reservado, el encabezado produjo ocho números corroborados entre dos lecturas del mismo motor. Siete coincidieron con el valor y la posición de referencia. El octavo fue un valor incorrecto, distinto de la orden de compra. En la prueba reservada se conservaron todas las respuestas existentes y no se detectaron confusiones con órdenes de compra. En los intentos de encabezado reservados, la latencia adicional mediana fue de 482 ms en las copias degradadas (40 intentos) y 660 ms en originales (11 intentos). Incluye encabezado ampliado y recorte de confirmación cuando corresponde. [Métricas y lotes](number_header.json)

**Decisión.** Mantener la variante de encabezado como experimento. Recuperó siete números degradados, por debajo del mínimo fijado de ocho, y agregó un error. El acuerdo entre dos lecturas del mismo motor permitió corroborar un carácter equivocado en esa muestra. La ruta optativa ya existente para acuerdo de página conserva su alcance.

La ejecución usó [1264e01](https://github.com/tomasgastaldi9-bit/OperiaLens/commit/1264e01), Chromium 156.0.8078.79 y Tesseract 5.5.0. Pasaron 28 pruebas, incluidas proyección de evidencia, conservación de ceros, conflicto de lecturas, orden de compra aislada y servicio.

```sh
OMP_THREAD_LIMIT=1 uv run --locked --no-group research --with 'xgboost-cpu==3.4.1' pytest -q \
  tests/test_number_header_reread.py tests/test_number_agreement_serving.py \
  tests/test_ml_v4_candidates.py tests/test_ml_v4_models.py tests/test_date_reread.py tests/test_serving.py
```
