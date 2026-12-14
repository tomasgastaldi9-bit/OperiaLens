# Prueba de la sugerencia de fecha en revisión

Se ejecutó la aplicación local de producción compilada en Chromium contra la API y el worker real de Tesseract. El mismo guion recorrió ocho documentos con la segunda lectura apagada y encendida. Incluyó cuatro acuerdos y los tres desacuerdos ya identificados en [FATURA2](date_reread.md), más un PDF sintético con fecha ambigua y vencimiento. La selección intencional cubre comportamientos de la interfaz. La frecuencia de estos casos en facturas reales queda por medir.

| Medida | Apagada | Encendida |
| --- | ---: | ---: |
| Sugerencias de fecha presentes | 0/8 | 4/8 |
| Fechas introducidas manualmente por el guion | 7/8 | 3/8 |
| Fechas revisadas exportadas según la referencia | 8/8 | 8/8 |
| Mediana del tiempo de extracción visible en el navegador | 397 ms | 505 ms |

El navegador verificó que el resaltado quedara dentro de la fila anotada para las cuatro sugerencias, y que los tres desacuerdos y la fecha ambigua quedaran vacíos y sin resaltado. El guion mantuvo la revisión humana como requisito y completó las fechas vacías con la referencia. Verificó el JSON descargado, incluida la distinción entre valor original y valor confirmado. Las fechas escritas manualmente se exportaron sin evidencia asociada.

La entrada manual bajó en cuatro documentos del lote. El tiempo informado mide el intervalo desde el clic en extraer hasta que aparece el formulario de revisión en una ejecución por configuración. Es una observación de latencia, con un tamaño de muestra pequeño. El guion usó las referencias al completar los campos, por lo que las exportaciones correctas comprueban el transporte del valor confirmado, y el ahorro de tiempo humano y la tasa de errores de revisión quedan por medir. [Mediciones por documento](date_review_e2e.json)

**Decisión.** La función queda disponible en el entorno local optativo con `OPERIA_REVIEW_DATE_REREAD=1`. Una prueba con revisores puede alternar la configuración entre dos lotes comparables y medir tiempo desde que aparece el formulario hasta la confirmación, ediciones de fecha y errores exportados. La demo alojada y la activación por defecto quedan pendientes de esa medición.

## Reproducir

Preparar los archivos locales con el Parquet de FATURA2 verificado por hash. La herramienta guarda los documentos y referencias bajo `private/`. La prueba usa los servicios locales del Playwright ya configurado en el proyecto. No se incluyen facturas en Git.

```sh
uv sync --locked --no-group research
uv run --locked --no-group research --with 'duckdb==1.4.3' python -m reports.fatura2.review_fixtures
export OPERIA_DATE_REVIEW_FIXTURES="$PWD/private/date-review"
export PLAYWRIGHT_CHROMIUM_EXECUTABLE=/usr/bin/chromium
cd web
npm ci
npm run build
OPERIA_REVIEW_DATE_REREAD=0 npx playwright test date-review.spec.ts --reporter=json
OPERIA_REVIEW_DATE_REREAD=1 npx playwright test date-review.spec.ts --reporter=json
```

La ejecución usó el flujo de [919eef2](https://github.com/tomasgastaldi9-bit/OperiaLens/commit/919eef2), Chromium 156 y Tesseract 5.5.0.
