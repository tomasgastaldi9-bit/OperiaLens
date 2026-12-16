# Piloto de revisión al borde con recortes fotográficos simulados

El piloto optativo en `/review?numberEdgeReview=1` usa cinco píxeles canónicos en el borde derecho. Esa distancia había marcado 45 de 47 prefijos en FATURA2 y 25 de 194 números completos. Ampliarla a diez había agregado un prefijo y 33 números completos a la revisión. El valor se mantiene editable y la verificación habitual sigue siendo requisito para exportar. [Ensayo anterior](number_edge_review.md)

## Evaluación independiente

Se usan 40 originales nuevos de [LedgerLens Synthetic Invoices](https://huggingface.co/datasets/Fawaz0ibra/ledgerlens-synthetic-invoices), otro generador sintético. Se toman las posiciones 41 a 50 por orden de hash dentro de cada combinación de diseño A/B y presencia de orden de compra. Se verifica que los ID y hashes de imagen sean disjuntos de los cuatro lotes anteriores. Se miden seis capturas por original.

- Imagen original.
- Simulación de foto con perspectiva fija, encuadre, gradiente de sombra de hasta 28 niveles de gris, reducción al 74 %, desenfoque gaussiano de 0,55 píxeles y JPEG 68.
- Tres copias con esa misma transformación y bordes derechos fijos en el 51 %, 70 % o 74 % del ancho, elegidos por encuadre relativo al documento.
- Control con el identificador completo y un borde derecho a seis píxeles de su región transformada antes de reducir. La posición de ese control usa la anotación y se informa separada de los recortes fijos.

Se proyecta la caja anotada con la misma homografía que la página y se corta en los límites del encuadre. Se puntúa un prefijo truncado cuando el texto es un prefijo estricto del número y la caja anotada cruza el borde. Para un número completo se exige coincidencia exacta e IoU de al menos 0,35. Se comparan los avisos de cinco y diez píxeles usando el extractor logístico con OCR y los ajustes predeterminados del servicio, y por separado la ruta experimental de encabezado con confirmación. Las métricas indican qué valores habría marcado la interfaz. Los 240 resultados corresponden a 40 originales sintéticos.

La prueba automatizada de navegador usa un raster aparte cuyo último dígito queda fuera de la captura. Tesseract devuelve el prefijo, la prueba incorpora el valor completo y verifica el flujo de confirmación y exportación. La medición de tiempo empieza en la orden automatizada de corrección y termina con exportación habilitada. Se hacen seis repeticiones con y seis sin aviso, con el orden equilibrado. Todas usan una corrección conocida y dejan el procesamiento OCR y la lectura humana fuera de esa medición.

## Reproducir

Usar Python 3.12.14, Tesseract 5.5.0 con inglés, Node 24.22.3 y Chromium local. El protocolo se fijó en el commit `bda3fee`. Preparar el Parquet y los lotes previos según los informes de [asociación por columna](number_column_locator.md), [recaptura](invoice_local_recapture.md) y [fila corroborada](number_aligned_row.md).

```sh
ledger=private/ml-v4/ledgerlens
recapture=private/ml-v4/local-recapture
rows=private/ml-v4/row-association
work_dir=private/ml-v4/edge-photo
mkdir -p "$work_dir"

uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.ledgerlens_number_cohort \
  --parquet "$ledger/test.parquet" --offset 40 --output "$work_dir/reserved"

export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_edge_photo_benchmark \
  --reserved "$work_dir/reserved" --previous "$ledger/rendered" "$ledger/reserved" \
  "$recapture/reserved" "$rows/reserved" --output "$work_dir/results.json"

cd web
npm run build
PLAYWRIGHT_CHROMIUM_EXECUTABLE=/usr/bin/chromium npm run test:e2e -- tests/number-edge-review.spec.ts tests/review.spec.ts
```

## Resultados

En LedgerLens, 80 regiones anotadas cruzaron el borde derecho del encuadre, de las cuales 20 quedaron totalmente fuera. El extractor con la configuración habitual se abstuvo en las 240 capturas. La ruta experimental acertó en 39 originales y 20 fotos de encuadre completo. No emitió prefijos en los recortes. Por lo tanto, este lote verifica la transferencia del ensayo y su encuadre, con un denominador de cero prefijos para comparar la cobertura del aviso. Las 240 fases experimentales terminaron dentro de los límites y el p95 fue de 1,31 s.

Como control suplementario se renderizaron 24 facturas sintéticas de Operia con seis familias y cuatro índices nuevos por familia. Se aplicaron las mismas transformaciones al encuadre completo, al recorte al 51 % y al control de número completo cercano al borde. La configuración del piloto y los dos umbrales se mantuvieron fijos. El control se puede ejecutar desde el commit `0c8a1fc`.

```sh
uv run --locked --no-group research python -m operia.number_edge_photo_benchmark \
  --control-only --output "$work_dir/control.json"
```

La prueba de navegador corrigió el número recortado y verificó la exportación firmada. Las 12 secuencias programadas pudieron corregir y habilitar el exportador. La mediana de tiempo automatizado fue de 111 ms con el aviso y 126,5 ms sin él. La ejecución compartió el entorno con el benchmark OCR. Ese tiempo incluye las acciones de Playwright, y la corrección programada partió del valor completo conocido. El ensayo carece de datos sobre el tiempo, la precisión y el esfuerzo de lectura de un revisor. Pasaron ocho pruebas de navegador, 41 pruebas Python, lint y build.

| Control Operia | Aciertos del extractor | Errores marcados a 5 px | Correctos marcados a 5 px | Correctos marcados a 10 px |
| --- | ---: | ---: | ---: | ---: |
| Foto completa | 4/24 | 0 | 0 | 0 |
| Recorte al 51 % | 6/24 | 4 | 0 | 0 |
| Número completo junto al borde | 12/24 | 0 | 0 | 1 |

El control soltó propuestas incorrectas en los recortes, con cero prefijos estrictos entre ellas. La distancia de cinco píxeles marcó cuatro errores del recorte al 51 % y ningún número correcto. Tampoco este control aporta suficientes prefijos para estimar cobertura. El ajuste de cinco píxeles queda optativo y la cobertura demostrada en otro generador sigue pendiente. [Métricas, manifiesto y tiempos automatizados](number_edge_photo.json)

**Siguiente experimento.** Medir un estado de revisión cuando el extractor se abstiene pese a tener una etiqueta de número utilizable. En un lote reservado, contar cuántas abstenciones contienen un número recuperable, cuántas muestran un recorte y cuántas indicaciones se disparan en capturas normales. Con esas tasas, preparar una prueba corta con revisor sobre casos sintéticos antes de decidir la activación por defecto.
