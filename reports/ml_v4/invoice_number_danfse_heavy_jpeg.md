# Recuperación de números DANFSe en JPEG al 53 %

WeasyPrint pasó de **0/5 a 3/5** en cada una de las dos rondas en JPEG al 53 %. El lote reservado de BrazilFiscalReport pasó de **0/4 a 2/4**.

## Diagnóstico y cambio

En la traza de la revisión anterior, dos JPEG fuertes de WeasyPrint fallaron en los rótulos, dos en el aislamiento y uno en la confirmación. Un recorte de casilla podía abarcar texto de la fila inferior. Ampliar o enfocar el encabezado y bajar el umbral de oscuridad, por separado, no produjo una recuperación confirmada en esa fuente. El ensayo con una sola banda horizontal mostró que se podía despejar la fila siguiente conservando evidencia útil. Dos modos sobre la misma imagen binarizada llegaron a coincidir en una lectura incorrecta en el lote reservado. La ruta integrada pide acuerdo en valor y solapamiento de evidencia entre una lectura en gris (PSM 7) y otra binarizada (PSM 10), con confianza mínima de 55 en ambas. [Banco de diagnóstico](../../operia/danfse_stage_benchmark.py) · [Localizador](../../operia/number_brazil_locator.py)

El piloto abre esta búsqueda cuando el número está vacío, el JPEG mide hasta 850 píxeles de ancho, tiene proporción vertical de 1,25 a 1,65, inclinación estimada inferior a 2° en valor absoluto y señales de DANFSe en el OCR de página. Se empieza por el encabezado compacto a 2×. Solo se prueba la imagen enfocada a 3× cuando la primera no localiza una casilla. La casilla conserva las reglas de título, clave, rótulos vecinos y posición. Se exige tinta a 1–3 píxeles del borde superior, un hueco de dos filas debajo de la primera banda y margen lateral. Se vuelve al localizador habitual con el tiempo restante cuando falla la ruta nueva. El intento compacto se puede reutilizar en el retorno. La sugerencia conserva el control de identificadores competidores. [Entrada a la ruta](../../operia/invoice_inference.py) · [Pruebas de aislamiento y desacuerdo](../../tests/test_number_brazil_locator.py)

Las medidas de píxeles acotan el experimento a encabezados degradados de tamaño comparable. La ruta puede gastar presupuesto en JPEG de resolución similar que no contienen una casilla aprovechable. Los lotes son públicos y las variantes de compresión son controladas. La cobertura y la latencia sobre carga de clientes siguen pendientes de medición.

## Comparación HTTP

Se compararon el código base `67320d4` y el candidato `22079c9` con la misma dependencia OCR, dos workers y dos solicitudes concurrentes. Se repitió WeasyPrint con orden invertido en la segunda ronda. Cada acierto requiere el valor exacto y una IoU de al menos 0,35 con la caja anotada en la imagen enviada. [Datos por solicitud](invoice_number_danfse_heavy_jpeg.json)

| Lote | Solicitudes por revisión | Números correctos | p95 anterior | p95 nuevo |
| --- | ---: | ---: | ---: | ---: |
| WeasyPrint | 60 | 28 → 34 | 4,26 s | 4,15 s |
| BrazilFiscalReport reservado | 16 | 3 → 5 | 3,55 s | 3,86 s |
| Regresión mixta | 32 | 15 → 18 | 3,34 s | 3,24 s |
| DANFE inclinados | 8 | 0 → 0 | 3,97 s | 4,07 s |

El p95 del candidato en WeasyPrint fue de 4,15 s y 4,22 s por ronda. Las dos rondas usan las mismas capturas.

Pasaron 61 pruebas. En 232 solicitudes HTTP se conservaron las sugerencias correctas y sus cajas, y los 22 recortes por revisión quedaron vacíos. Los demás campos coincidieron. Hubo cero sugerencias incorrectas, confusiones de identificador y errores HTTP. Los cuatro lotes quedaron dentro del objetivo de p95 de 5 s. La traza local coincidió con las decisiones HTTP de las 26 variantes DANFSe al 53 % o con recorte incompleto que se trazaron.

El siguiente paso es reservar una tercera fuente pública con varias plantillas o versiones de generador y congelar las reglas antes de medir. El lote debe incluir compresión, desenfoque y perspectiva, con números anotados en el JPEG original y casos recortados o sin número visible. Medir recuperación, abstenciones, sugerencias incorrectas y p95 por perfil permitirá decidir si conviene ampliar el piloto.

## Reproducir

Preparar las fuentes de [WeasyPrint](invoice_number_danfse_wide_transfer.md#reproducir), [regresión mixta](invoice_number_brazil_external.md#reproducir) y [DANFSe reservado](invoice_number_danfse_latency.md#reproducir). Se usaron Python 3.12.14, Tesseract 5.5.0, OpenCV 5.1.0, Pillow 13.0.0 y dos CPU en cgroups.

```sh
root="$PWD/private/ml-v4"
out="$root/danfse-heavy"
mkdir -p "$out/prior"
git archive 67320d4 | tar -x -C "$out/prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.danfse_stage_benchmark \
  --root "$root" --groups service_transfer service_holdout service_regression \
  --profiles jpeg_53 partial --output "$out/trace.json"
for group in service_transfer service_holdout regression goods_tilt; do
  rounds=1
  if [ "$group" = service_transfer ]; then rounds=2; fi
  uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
    --root "$root" --before "$out/prior" --groups "$group" --rounds "$rounds" --output "$out/$group.json"
done
OPERIA_VERIFY_LEAN=1 uv run --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py tests/test_number_pilot_gate.py \
  tests/test_number_role_evidence.py tests/test_number_brazil_locator.py tests/test_session41.py \
  tests/test_external_header_benchmark.py
```
