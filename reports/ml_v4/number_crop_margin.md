# Diagnóstico del margen del recorte de número

Se repite el lote degradado de 40 documentos del [ensayo de localización](number_paddle_locator.md). Las cajas, etiquetas y candidatos se generan con el mismo PaddleOCR de encabezado. Se auditan los 10 candidatos que tenían número y evidencia correctos, junto a los demás candidatos elegibles para medir errores.

Se compara Tesseract PSM 7 con margen horizontal de 0,15, 0,40 y 0,70 alturas de caja en desarrollo. Se mantiene el margen vertical de 0,15, el escalado y la regla de igualdad con el número del encabezado. Se registra qué fracción de la caja anotada quedó en el recorte, la salida OCR y los nuevos errores. Si una lectura mejora con más margen y el recorte anterior cubría solo parte de la caja anotada, se clasifica como recuperación asociada a mayor cobertura. Si aun con la caja completa la lectura difiere, la evidencia apunta a un fallo de reconocimiento o segmentación. Los recortes y lecturas se guardan localmente.

Se selecciona el margen con más aciertos con evidencia entre las variantes sin errores nuevos en desarrollo. Se prefiere el margen menor en caso de empate. Si ninguna variante supera la base bajo ese criterio, se conserva el margen de 0,15 como control. La selección queda fijada antes de evaluar el lote reservado.

El lote reservado usa los últimos cuatro originales de cada diseño según el orden por hash de ID. Son los 20 documentos de Hyperbots que quedan después de los cuatro estudios anteriores. Se evalúan los originales y sus copias JPEG al 55 %, con comprobación de ID y hashes de imagen disjuntos. El umbral sigue siendo ocho aciertos nuevos con evidencia en degradadas, cero errores nuevos y conservación de las respuestas previas. La menor muestra limita la precisión de las estimaciones. La ruta experimental se ejecuta fuera del worker principal debido al fallo de memoria observado en el estudio anterior.

## Reproducir

Preparar los cuatro lotes previos y los pesos de PaddleOCR según [el ensayo de localización](number_paddle_locator.md). Ejecutar desde la raíz con Chromium y Tesseract 5.5.0 con inglés. La etapa de prueba lee la selección de desarrollo y comprueba que coincide con el criterio publicado.

```sh
work_dir=private/ml-v4/hyperbots
node reports/ml_v4/render_hyperbots.mjs "$work_dir/source.jsonl" "$work_dir/margin" margin
OMP_THREAD_LIMIT=1 uv run --locked --no-group research python -m operia.number_crop_margin_benchmark \
  --previous "$work_dir/rendered" "$work_dir/reserved" "$work_dir/confirmation" \
  --development "$work_dir/localization" --holdout "$work_dir/margin" \
  --audit "$work_dir/margin-audit" --output "$work_dir/margin-development.json"
OMP_THREAD_LIMIT=1 uv run --locked --no-group research python -m operia.number_crop_margin_benchmark \
  --previous "$work_dir/rendered" "$work_dir/reserved" "$work_dir/confirmation" \
  --development "$work_dir/localization" --holdout "$work_dir/margin" \
  --selection "$work_dir/margin-development.json" --output "$work_dir/margin-holdout.json"
```

La latencia de encabezado incluye OCR Paddle con el modelo cargado y confirmación del valor. Cada margen conserva un cronómetro separado para la confirmación. La mediana de OCR Paddle se registra por condición.
