# Segunda búsqueda del encabezado DANFSe en JPEG

Para el JPEG con CNPJ alfanumérico, la búsqueda ancha pasó de dos ejecuciones de OCR a una. El perfil registró 1,80 s antes y 0,70 s con el atajo. Las dos comparaciones HTTP confirmaron el mismo número.

## Cambio

El caso de CNPJ alfanumérico a escala 64 % encontraba una casilla DANFSe en el recorte compacto con PSM 11. PSM 6 no encontraba una casilla en ese recorte. El encabezado ancho repetía PSM 11 y luego encontraba con PSM 6 la región que finalmente permitía confirmar el número.

Cuando un único modo delimitó la casilla en el recorte compacto y la página es un JPEG DANFSe, el encabezado ancho empieza por el modo complementario. Se puede detener la búsqueda cuando esa lectura encuentra una casilla con una intersección sobre unión (IoU) de al menos 0,35 respecto de la compacta y las relecturas del número satisfacen la confirmación habitual. Los rótulos de ambos recortes aportan evidencia geométrica antes de aceptar el resultado. Si falta acuerdo o el número no se confirma, se ejecuta el segundo modo del encabezado ancho y se conserva la prioridad original al evaluar los resultados. El atajo puede ahorrarse un escaneo completo. Los casos sin región en el recorte compacto conservan los dos modos de búsqueda amplia. [Localizador](../../operia/number_brazil_locator.py)

## Medición

Se comparó la revisión anterior con el candidato mediante dos workers y hasta dos solicitudes simultáneas. El lote reservado se repitió dos veces con el orden de revisiones invertido en la segunda ronda. La regresión mixta se ejecutó una vez por revisión. El lote reservado ya se había usado en el estudio anterior y el CNPJ alfanumérico se usó para diagnosticar la ruta. El resultado mide el cambio sobre las mismas capturas públicas.

| Lote | Solicitudes por revisión | p95 anterior | p95 candidato | Números correctos |
| --- | ---: | ---: | ---: | ---: |
| DANFSe reservado | 32 | 5,43 s | 4,98 s | 6 → 6 |
| Regresión mixta | 32 | 5,59 s | 4,48 s | 15 → 15 |

Los tiempos por ronda del JPEG diagnóstico fueron 5,43 s → 4,97 s y 5,46 s → 4,75 s. En el perfil completo del lote, las llamadas al encabezado ancho pasaron de 12 a 11.

Pasaron 50 pruebas. Las 128 solicitudes HTTP conservaron los aciertos previos y las abstenciones de los recortes incompletos, sin respuestas fallidas ni confusiones con la clave o el recibo. Los números, sus cajas y los demás campos coincidieron en todas las comparaciones.

El siguiente paso es validar el atajo en documentos públicos de otro generador DANFSe, con compresión, inclinación y recortes controlados. El lote reservado quedó debajo de 5 s con poco margen. Conviene repetir el comparativo de caja, confirmación y latencia antes de ampliar el piloto.

## Reproducir

Preparar los PDF y XML públicos indicados en el [informe DANFSe anterior](invoice_number_danfse_latency.md#reproducir). Se usaron Python 3.12.14, Pillow 13.0.0, OpenCV 5.1.0 y Tesseract 5.5.0, con el cupo de dos CPU y los límites de hilos que se muestran abajo. El perfil registra duración, modo y dimensiones del raster de cada llamada. Se considera encabezado ancho el raster brasileño de PSM 6 u 11 con una altura superior al 32 % del ancho, umbral que separa los dos recortes en las páginas verticales de este lote. [Resultados por captura](invoice_number_danfse_wide_fallback.json)

```sh
repo="$PWD"
root="$repo/private/ml-v4"
out="$root/danfse-wide"
mkdir -p "$out/prior"
git archive 5baf0b0 | tar -x -C "$out/prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$root" --before "$out/prior" --groups service_holdout regression \
  --output "$out/http.json"
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$root" --profile --groups service_holdout --output "$out/profile-after.json"
(
  cd "$out/prior" &&
  PYTHONPATH="$PWD" "$repo/.venv/bin/python" "$repo/operia/number_brazil_latency_benchmark.py" \
    --root "$root" --profile --groups service_holdout --output "$out/profile-before.json"
)
```
