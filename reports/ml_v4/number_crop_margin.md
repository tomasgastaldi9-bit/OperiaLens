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

## Diagnóstico de desarrollo

| Margen horizontal, en alturas de caja | Recortes con toda la caja de referencia | OCR con el número exacto más texto | Lecturas con texto sin el número exacto | Lecturas vacías | Sugerencias correctas nuevas |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0,15 | 10 | 5 | 4 | 1 | 0 |
| 0,40 | 10 | 6 | 3 | 1 | 0 |
| 0,70 | 10 | 6 | 3 | 1 | 0 |

Se inspeccionaron los 30 recortes de los diez casos localizados correctamente. Los recortes incluyen parte o toda la etiqueta junto al valor. Por ejemplo, Tesseract devolvió una línea con el prefijo «No.» seguido del número exacto. El normalizador actual exige que la línea completa sea un identificador. Por eso rechaza también lecturas que contienen el número correcto junto a la etiqueta. En otros casos quedaron sustituciones de caracteres o una lectura vacía, aun con toda la caja de referencia. El margen de 0,15 se mantuvo como control según el criterio fijado. [Métricas de desarrollo y selección](number_crop_margin_development.json)

## Evaluación reservada y decisión

| Condición | Documentos | Aciertos con evidencia antes del encabezado | Aciertos nuevos | Errores nuevos | Latencia mediana del encabezado cuando se intentó |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 20 | 8 | 0 | 0 | 5,40 s en 6 intentos |
| Degradada | 20 | 0 | 0 | 0 | 2,46 s en 20 intentos |

En las copias degradadas se localizaron diez candidatos. Ninguno se confirmó con el margen de control. Se conservaron las respuestas anteriores en los dos grupos. El criterio para una prueba local quedó por debajo del umbral de ocho aciertos. El resultado tampoco cambia el límite de memoria observado al ejecutar Paddle bajo el presupuesto del worker principal. [Resultados reservados](number_crop_margin_holdout.json)

El siguiente experimento consiste en usar las cajas de palabras del OCR de confirmación para separar el número del resto de la línea. Debe exigir coincidencia exacta con el candidato del encabezado y rechazar las líneas ambiguas o las que incluyan una orden de compra como posible valor. Hyperbots ya se usó en su totalidad y hace falta otro corpus para la siguiente evaluación reservada.

Pasaron 24 pruebas. El código de evaluación quedó fijado en `436897e` y la selección se publicó en `6af1d75` antes de ejecutar el lote reservado. El entorno usó Chromium 156, Tesseract 5.5.0 y PaddleOCR 3.8.0 con PaddlePaddle 3.3.1.
