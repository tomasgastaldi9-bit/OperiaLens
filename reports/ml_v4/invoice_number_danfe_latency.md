# Latencia de OCR DANFE MOC 7.0

El primer lote MOC 7.0 pasó de **5,64 s a 4,54 s en p95**, una reducción del 19 % en dos rondas sobre las mismas 24 capturas. El resultado quedó por debajo del objetivo de 5 s.

## Qué cambió

El perfil registró el tiempo de OCR de página y de cada llamada localizada. En las 44 capturas MOC 7.0, las lecturas de encabezado en PSM 11 y 6 consumieron 47,25 s de los 53,67 s de OCR localizado. El OCR de página consumió otros 46,40 s. Las dos llamadas de palabra exactamente repetidas consumieron 0,28 s en total. Estos tiempos del perfil secuencial sirven para atribuir costo. El p95 del endpoint se midió aparte con dos workers.

- Si el OCR de página y el primer OCR de encabezado delimitan la misma región DANFE, la ruta puede omitir el segundo escaneo ancho al obtener dos lecturas válidas del número. El recorte y su evidencia deben superponerse con la región de página. Si falta acuerdo o la confirmación falla, se usa la búsqueda completa.
- Si un JPEG vertical presenta el aviso de portal y ninguna región DANFE utilizable en el OCR de página, se intenta primero el recorte diseñado para el bloque «Nº» y «Série». Cuando el recorte no basta, se ejecuta la búsqueda habitual y se evita volver a intentar ese mismo recorte.
- Dentro de la misma solicitud, una relectura idéntica reutiliza los tokens de la combinación de píxeles, modo de imagen, dimensiones y modo de segmentación. Dos modos diferentes conservan lecturas distintas. El OCR de página reutiliza el aplanado de fondo ya calculado para estimar la inclinación cuando no se aplicó una rotación. Si se rota la imagen, se vuelve a preparar la página rotada.

El atajo para JPEG usa el mismo localizador de contexto fiscal y exige nueve dígitos concordantes en cajas superpuestas. Puede entregar la caja de un recorte distinto cuando adelanta esa ruta. Se comparan el número exacto, el cambio de caja y el resto de los campos por separado. [Localizador](../../operia/number_brazil_locator.py) · [Preprocesado de página](../../operia/audit_ocr.py)

## Comparación por HTTP

El comparativo usa el piloto completo sobre las mismas capturas y los mismos dos workers, con una revisión por ejecución. Los lotes MOC 7.0 se repiten dos veces e invierten el orden entre revisiones en la segunda ronda. La regresión externa y ERP Brasil se ejecutan una vez. Cada fila identifica el hash de la captura y conserva las decisiones de acierto o abstención, junto con los cambios de número, caja u otros campos. Los resultados exportados incluyen tiempos y comparaciones de campos sin guardar sus valores. [Datos por captura y ronda](invoice_number_danfe_latency.json)

| Lote | Solicitudes por revisión | p95 anterior | p95 candidato | Números correctos antes y después |
| --- | ---: | ---: | ---: | ---: |
| MOC 7.0, primer lote | 48 | 5,64 s | 4,54 s | 28 → 28 |
| MOC 7.0, segundo lote | 40 | 4,35 s | 4,06 s | 20 → 20 |
| Regresión DANFE y DANFSe | 32 | 5,68 s | 5,74 s | 14 → 14 |
| Regresión ERP Brasil | 16 | 4,71 s | 4,40 s | 11 → 11 |

Pasaron 48 pruebas. En 272 solicitudes se conservaron los aciertos previos y las 34 abstenciones esperadas por revisión. No hubo errores HTTP, números incorrectos ni confusiones con la clave de acceso o el recibo. El número, su caja y los demás campos coincidieron en todas las comparaciones.

En el perfil secuencial, las llamadas al OCR de encabezado pasaron de 79 a 66 y las relecturas cortas de 71 a 69. Las llamadas duplicadas detectadas pasaron de 2 a 0. El segundo lote MOC 7.0 tuvo una ronda ligeramente más lenta, aunque el p95 combinado bajó. La latencia absoluta depende de la carga del entorno y de la densidad de las facturas.

El siguiente paso es perfilar DANFSe con la misma separación entre OCR de página, encabezado y confirmación. Las cinco solicitudes más lentas de la regresión externa fueron DANFSe y el p95 de ese lote quedó en 5,74 s. Medir una reducción de ese p95 conservando decisiones y abstenciones antes de ampliar el piloto.

## Reproducir

Preparar las fuentes de [MOC 7.0](invoice_number_danfe_moc_jpeg.md#reproducir), [ERP Brasil](invoice_number_danfe_header.md#reproducir) y [regresión externa](invoice_number_brazil_external.md#reproducir) bajo el mismo directorio. El benchmark usó Python 3.12.14, Tesseract 5.5.0, OpenCV 5.1.0 y Pillow 13.0.0. Las cuatro variables de hilos se fijaron en 1. El entorno de benchmark informó un cupo de dos CPU en cgroups.

```sh
repo="$PWD"
fixtures="$repo/private/ml-v4"
out="$fixtures/danfe-latency"
mkdir -p "$out/prior"
git archive 6840c3a | tar -x -C "$out/prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$fixtures" --before "$out/prior" --groups moc_first moc_second regression erp \
  --output "$out/http.json"
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$fixtures" --profile --output "$out/profile-after.json"
(
  cd "$out/prior" &&
  PYTHONPATH="$PWD" "$repo/.venv/bin/python" "$repo/operia/number_brazil_latency_benchmark.py" \
    --root "$fixtures" --profile --output "$out/profile-before.json"
)
```

La suite de regresión del cambio se ejecutó con el perfil de serving liviano.

```sh
OPERIA_VERIFY_LEAN=1 uv run --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py tests/test_number_pilot_gate.py \
  tests/test_number_role_evidence.py tests/test_number_brazil_locator.py tests/test_session41.py
```
