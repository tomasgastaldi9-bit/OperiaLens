# Reevaluación del aviso de recaptura con asociación por fila

El objetivo es medir cuánto cambia el aviso al incorporar la [asociación corroborada por la fila de fecha](number_aligned_row.md). Se comparan las decisiones sobre los mismos tokens y capturas. Los localizadores previos conservan precedencia. La fila adicional solo puede producir una confirmación cuando esos localizadores se abstienen. Una confirmación de la ruta adicional puede evitar un aviso. Si falla su proceso de confirmación, la comparación anterior conserva el resultado de su lectura de encabezado.

| Variante | Confirmación | Umbrales del aviso |
| --- | --- | --- |
| Global anterior | Localizadores previos | Confianza global del ensayo anterior, 0,85 |
| Local anterior | Localizadores previos | Global 1,00 y confianza local 100 |
| Local con fila alineada | Incluye la fila corroborada | Global 1,00 y confianza local 100 |
| Local recalibrado | Incluye la fila corroborada | Calibración en LedgerLens |

La recalibración usa los 40 documentos LedgerLens ya vistos en el [ensayo de recaptura](invoice_local_recapture.md), con las mismas siete variantes. Elige los umbrales que maximizan la detección de capturas sin lectura exacta con un tope del 10 % de avisos innecesarios en desarrollo. Los empates favorecen menos falsos avisos y umbrales menores. La evaluación usa 40 originales reservados de FATURA2, un generador distinto de LedgerLens, con cinco plantillas de ocho facturas. El materializador excluye por ID y bytes los lotes usados para los ensayos anteriores de memoria, OCR liviano y calidad de captura, además de los lotes históricos de FATURA2. Algunas plantillas de FATURA2 se habían usado en esos ensayos. El resultado transferido corresponde a documentos nuevos de esas plantillas.

Se comparan originales, reducción al 55 % en JPEG 35, dos desenfoques gaussianos y tres recortes del 24 % izquierdo, 28 % derecho y 22 % superior. Los parámetros y la proyección de las cajas son los del [ensayo inicial](invoice_local_recapture.md). La medida de lectura exige un token exacto dentro de la región. En desarrollo LedgerLens exige un IoU de 0,35 y en evaluación FATURA2 exige 80 % del área de la caja dentro de la fila anotada. Un aviso es innecesario si existe esa lectura exacta. El criterio exige un máximo del 10 % de avisos innecesarios, detectar más de la mitad de las capturas sin lectura exacta y cero confirmaciones incorrectas nuevas.

La fase aislada de encabezado y confirmación tiene 25 s de reloj compartidos, 1.536 MiB de espacio de direcciones y 20 s de CPU como límite blando por proceso de OCR. El benchmark prueba esa fase sobre las 280 capturas de cada lote. Se miden aciertos, fallos y latencia de esta fase. La inferencia primaria y un flujo web completo quedan fuera del ensayo.

## Reproducir

Usar Python 3.12.14, Pillow 13.0.0 y Tesseract 5.5.0 con inglés. Preparar los lotes previos con los informes [FATURA2](number_worker_benchmark.md), [OCR liviano](number_light_ocr.md), [calidad de captura](invoice_capture_quality.md) y [recaptura](invoice_local_recapture.md). El protocolo se fijó en el commit `3234975` antes del OCR reservado.

```sh
prior=private/ml-v4/number-worker
ledger=private/ml-v4/ledgerlens
light=private/ml-v4/light-ocr
quality=private/ml-v4/capture-quality
work_dir=private/ml-v4/recapture-recheck
mkdir -p "$work_dir"

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.fatura_number_worker_cohort \
  --fatura "$prior/fatura-source" --output "$work_dir/reserved" \
  --exclude "$prior/fatura/manifest.json" --exclude "$light/reserved/manifest.json" \
  --exclude "$quality/reserved/manifest.json"

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.invoice_recapture_recheck \
  --development private/ml-v4/local-recapture/reserved --reserved "$work_dir/reserved" \
  --previous-ledger "$ledger/rendered" "$ledger/reserved" \
  --previous-fatura "$prior/fatura" "$light/reserved" "$quality/reserved" \
  --output "$work_dir/results.json"
```

## Resultados

En desarrollo, la asociación con fecha agregó 52 confirmaciones correctas, con cero errores nuevos. Mantener los umbrales anteriores redujo los avisos innecesarios de 137 a 85 de 156 capturas legibles. La recalibración fijó el umbral global en 0,35 y la confianza local en 50. Detectó 65 de 124 capturas sin lectura exacta y avisó en 13 de 156 legibles.

| Variante, FATURA2 reservada | Avisos en capturas sin lectura exacta | Avisos innecesarios |
| --- | ---: | ---: |
| Global anterior | 109/143 (76,2 %) | 2/137 (1,5 %) |
| Local anterior | 127/143 (88,8 %) | 11/137 (8,0 %) |
| Local con fila alineada | 127/143 (88,8 %) | 11/137 (8,0 %) |
| Local recalibrado | 83/143 (58,0 %) | 0/137 (0,0 %) |

La asociación con fecha se abstuvo en el lote FATURA2. La reducción de 11 a cero avisos innecesarios en ese lote provino de los umbrales recalibrados. El aviso recalibrado detectó 79 de 80 casos de reducción fuerte o desenfoque fuerte. En recortes derechos detectó 2 de 29 capturas sin lectura exacta y en superiores 1 de 24. Cumplió el objetivo agregado y dejó una diferencia importante entre tipos de daño.

La ruta anterior confirmó correctamente 126 números y emitió nueve confirmaciones incorrectas, todas en recortes derechos. La variante agregó cero confirmaciones incorrectas. Las 280 fases aisladas reservadas cumplieron los límites y el p95 fue de 0,34 s. Pasaron 39 pruebas. [Métricas, manifestación de cohortes y diagnóstico](invoice_recapture_recheck.json)

La repetición del recorte derecho verificó que las nueve confirmaciones incorrectas eran prefijos de los números correctos. En los nueve casos, la caja anotada cruzaba el borde del recorte y la evidencia del valor confirmado terminaba a cinco píxeles o menos del borde derecho de la página canónica de 760 píxeles de ancho. La ruta anterior y la segunda lectura coincidieron en un fragmento de la misma imagen.

**Siguiente experimento.** Probar una abstención por evidencia pegada al borde para evitar confirmar números truncados. Medir cuántos errores de prefijo elimina y cuántos números completos omite en otro lote con recortes y números legítimos cerca del margen. Volver a medir el aviso con ese cambio antes de una prueba en la app.
