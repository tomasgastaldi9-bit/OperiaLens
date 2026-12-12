# Validación de recuperación en otros diseños

El experimento compara el extractor completo de Operia Lens, que combina reglas con el modelo logístico congelado, contra el mismo extractor con una segunda oportunidad para número, fecha e importes. El respaldo solo actúa si el extractor se abstuvo. Los pesos del modelo se mantienen fijos.

## Muestra y fuentes

DocILE describe una descarga con token y no había uno disponible. Los metadatos públicos de useKled indicaron aprobación manual. El subconjunto RVL-CDIP indicó licencia «other» y sus permisos de origen siguieron sin verificarse. El experimento usa 32 PDF sintéticos reproducibles sobre ocho diseños, cuatro combinaciones de importes e identificadores por diseño. Cada PDF pasó una vez por texto nativo y una vez por OCR forzado, para un total de 64 ejecuciones pareadas. Las dos rutas comparten documentos y las cuatro variantes por diseño comparten estructura. [DocILE](https://github.com/rossumai/docile#download-the-dataset) · [useKled](https://huggingface.co/datasets/useKled/business-invoices) · [RVL-CDIP](https://huggingface.co/datasets/chainyo/rvl-cdip-invoice)

Los diseños cubren etiquetas alternativas, fecha ISO y vencimiento coexistentes, fecha de emisión ambigua, encabezados desplazados, intercambio de subtotal e impuesto, total en primera posición, descuento y retención. Las referencias se generan al dibujar cada valor, incluida su posición en la página. Un acierto localizado exige valor exacto e intersección sobre unión de al menos 0,35 entre la evidencia y la caja de referencia. Las fechas ambiguas se excluyen de los valores esperados y cualquier predicción en esos casos se cuenta como incorrecta.

## Resultado y decisión

| Campo | Referencias | Aciertos del extractor | Aciertos con respaldo | Errores nuevos | Decisión |
| --- | ---: | ---: | ---: | ---: | --- |
| Número | 64 | 0 | 56 | 0 | Primer candidato para validar con documentos externos. Las ocho ejecuciones con `Bill identifier` quedaron sin recuperar. |
| Fecha de emisión | 56 | 8 | 40 | 0 | Mantener la abstención en fechas ambiguas. Investigar por qué el OCR y la selección actuales priorizan el vencimiento en algunos diseños antes de integrar. |
| Subtotal | 64 | 0 | 32 | 8 | Exigir relación con el encabezado de la columna. |
| Impuesto | 64 | 0 | 32 | 8 | Exigir relación con el encabezado de la columna. |
| Total | 64 | 0 | 40 | 0 | Exigir evidencia de qué columna representa el total y contemplar ajustes. |

Los 200 aciertos nuevos tuvieron evidencia localizada. Ocho fechas incorrectas que ya devolvía el extractor se mantuvieron en ambas variantes. En las rutas OCR de descuento y retención, el extractor seleccionó el vencimiento del 17 de mayo en lugar de la fecha de emisión del 17 de abril. Eso requiere evaluar la evidencia de la fecha aunque el extractor haya devuelto un valor.

Intercambiar subtotal e impuesto conserva su suma y provocó 16 valores incorrectos entre ambos campos. El respaldo se abstuvo en los importes con total en primera posición, descuento o retención en esta muestra. La siguiente versión de importes requiere asociar valores con encabezados y representar los ajustes explícitamente. Se mantuvo la variante en evaluación. Los resultados sintéticos orientan qué probar en el flujo de revisión, y la precisión en diseños externos sigue pendiente. [Métricas agregadas](metrics.json)

## Reproducción

Ejecutar desde la raíz con Tesseract 5.5.0 y datos de inglés. El informe completo incluye valores, cajas y hashes SHA-256 de los PDF. El agregado versionado omite el listado de predicciones. Los fixtures usan PDF deterministas y no requieren descargas de documentos.

```sh
OMP_THREAD_LIMIT=1 uv run --locked --no-group research python -m operia.invoice_layout_benchmark --output private/invoice-layouts.json --jobs 4
OMP_THREAD_LIMIT=1 uv run --locked --no-group research pytest -q tests/test_public_invoice_benchmark.py tests/test_invoice_layout_benchmark.py tests/test_real_invoice.py tests/test_serving.py
```

La ejecución usó [5e65ff1](https://github.com/tomasgastaldi9-bit/OperiaLens/commit/5e65ff1f99887a7700ee4d6f5ba9905d34bff7b6) sobre el extractor servido en `42ac50a`. Se ejecutaron 22 pruebas.
