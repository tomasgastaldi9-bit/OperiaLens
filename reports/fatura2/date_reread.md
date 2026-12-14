# Segunda lectura de la fecha de emisión

La variante de cabecera ofrece una fecha y la caja del valor cuando el extractor base se abstiene. La segunda lectura recorta esa caja del ráster sin el preprocesamiento del OCR global, agrega un margen, amplía tres veces, agrega un borde blanco y ejecuta Tesseract en modo de una sola línea (PSM 7). Se conserva la sugerencia únicamente si ambas lecturas coinciden tras normalizarlas. Una lectura ambigua, ausente o distinta deja el campo en revisión. Los valores que ya devuelve el extractor conservan su evidencia y se saltean esta etapa. Los pesos del modelo son los del extractor original.

| FATURA2 | Facturas | Fechas anotadas | Aciertos antes → después | Errores antes → después |
| --- | ---: | ---: | ---: | ---: |
| Reproducción del lote anterior | 48 | 42 | 12 → 12 | 2 → 0 |
| Ocho plantillas nuevas reservadas | 48 | 48 | 8 → 8 | 1 → 0 |

Todos los aciertos conservaron la evidencia dentro de la región anotada. En los tres desacuerdos, el recorte leyó el valor de referencia. La política se abstuvo en los tres para respetar el criterio de acuerdo. La nueva muestra usa las siguientes ocho plantillas por hash de nombre, después de las ocho del experimento anterior. Se verificó que no se repitan plantillas ni hashes de imágenes de los lotes anteriores. La base se abstuvo en ambos lotes FATURA2, por lo que se comprobó la preservación de fechas correctas con controles sintéticos por texto nativo y por OCR. [Métricas y manifiestos](date_reread.json)

## Prueba optativa en el flujo de revisión

El servicio local emite la fecha corroborada como un campo con evidencia y estado `review_required`. El revisor puede verificarla o corregirla antes de exportar. Para probarlo, iniciar el backend de la interfaz con `OPERIA_REVIEW_DATE_REREAD=1`. La opción se aplica a la ruta Tesseract. La prueba de integración realmente envía un PDF a la API, lanza el worker y verifica la evidencia y el estado de revisión de la respuesta con la opción encendida y apagada. El ajuste de Compose permite pasar la variable al backend local. La aplicación alojada sigue pendiente de un piloto con facturas reales. El OCR de las dos lecturas comparte motor, por lo que el acuerdo todavía puede reproducir un mismo error.

## Reproducir

El lote de FATURA2 está fijado por revisión y SHA-256. Ver [procedencia y licencia](README.md).

```sh
OMP_THREAD_LIMIT=1 uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.external_header_benchmark --partition train --reread
OMP_THREAD_LIMIT=1 uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.external_header_benchmark --partition train --fresh-templates --reread
OMP_THREAD_LIMIT=1 uv run --locked --no-group research pytest -q tests/test_date_reread.py tests/test_header_policy_experiment.py tests/test_external_header_benchmark.py tests/test_issue_date_benchmark.py tests/test_invoice_layout_benchmark.py tests/test_public_invoice_benchmark.py tests/test_real_invoice.py tests/test_serving.py
```

El experimento ejecutó la política de [d0b2ce2](https://github.com/tomasgastaldi9-bit/OperiaLens/commit/d0b2ce2) con Tesseract 5.5.0 y DuckDB 1.4.3. Los valores y cajas individuales quedan en la salida local. Solo se publican el manifiesto y las métricas.

El seguimiento en Chromium, con exportación y comparación del trabajo de ingreso manual, está en [Prueba de revisión](date_review_e2e.md).
