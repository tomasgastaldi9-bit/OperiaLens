# Realce del encabezado DANFSe ante perspectiva y desenfoque

El candidato recuperó **1 de 4** números Go con perspectiva y desenfoque en la segunda ronda. En la primera ronda, las cuatro capturas quedaron vacías. El p95 del lote Go se mantuvo en **4,66 s**.

## Diagnóstico y cambio

El escaneo de cabecera con nitidez convencional recuperó parte de los rótulos, aunque seguía perdiendo el límite inferior de la casilla. Una prueba de deconvolución recuperó la firma geométrica completa en la plantilla especial. El recorte de esa plantilla dejaba un margen inferior insuficiente para aislar los dígitos. [Diagnóstico en el commit experimental](https://github.com/tomasgastaldi9-bit/OperiaLens/blob/4883f161467249aea149158ad5d793e05a474fb8/operia/danfse_blur_diagnosis.py)

El candidato añadió una lectura PSM 6 del encabezado compacto ampliado a 3× tras dos escaneos que terminan sin casilla. Usa cuatro iteraciones Richardson–Lucy con un kernel gaussiano de sigma 0,65 píxeles para recuperar trazos finos. Conserva las comprobaciones de título DANFSe, clave superior, rótulo del número, vecino y rótulo inferior. Solo en esta ruta reduce los márgenes que separan la casilla de ambos rótulos, sin cruzarlos. Se relee la palabra en la región realzada con la confirmación habitual de valor y solapamiento. [Realce y localización en el commit experimental](https://github.com/tomasgastaldi9-bit/OperiaLens/blob/4883f161467249aea149158ad5d793e05a474fb8/operia/number_brazil_locator.py)

El realce conserva las dimensiones del raster. Al calcular la caja se usan las coordenadas del JPEG de entrada. El intento comparte el plazo de 4,6 s del piloto. El costo adicional se concentra en JPEG angostos con señal DANFSe y sin casilla localizada. La deconvolución puede amplificar ruido de compresión, por lo que se conservan la relectura y los controles de rol del número.

## Comparación HTTP

Se compararon `dbf40cd` y `4883f16` con dos workers. Se repitieron las 38 variantes Go y se agregaron cinco capturas WeasyPrint con perspectiva y desenfoque, reducidas al 53 %. El orden se invirtió en la segunda ronda. Los cuatro lotes históricos adicionales se ejecutaron una vez. Un acierto exige número exacto y una IoU de al menos 0,35 con la caja anotada. [Resultados por solicitud](invoice_number_danfse_blur_restoration.json)

| Lote | Solicitudes por revisión | Aciertos antes → después | p95 antes → después |
| --- | ---: | ---: | ---: |
| Go ampliado | 76 | 27 → 26 | 4,66 s → 4,66 s |
| WeasyPrint con perspectiva y desenfoque | 10 | 0 → 0 | 1,50 s → 1,52 s |
| WeasyPrint histórico | 30 | 16 → 15 | 4,66 s → 4,66 s |
| Regresión mixta | 32 | 18 → 18 | 4,10 s → 3,92 s |
| BrazilFiscalReport reservado | 16 | 5 → 5 | 4,43 s → 4,54 s |
| DANFE inclinados | 8 | 0 → 0 | 4,28 s → 4,38 s |

Se compararon 344 solicitudes HTTP y pasaron 73 pruebas. En Go ampliado, los pares con ambas degradaciones fueron 0/4 → 0/4 y 0/4 → 1/4. En WeasyPrint con perspectiva y desenfoque, los pares con ambas degradaciones fueron 0/5 → 0/5 y 0/5 → 0/5. Los controles sin número quedaron vacíos, y se registraron cero sugerencias incorrectas y cero errores HTTP. Los cambios de decisión se detallan por lote.

Se retiró el realce de la ruta activa. El código experimental y sus pruebas siguen disponibles en `4883f16`. La recuperación observada apareció en una de las dos rondas. Se registraron cuatro abstenciones donde la base había acertado, tres sobre perspectiva simple u opuesta en el lote Go y una sobre un PDF en WeasyPrint. Las cuatro solicitudes agotaron o rozaron el plazo de recuperación. Sus perfiles no entran al realce para JPEG angostos. Con estas corridas no se puede atribuir el cambio de decisión al realce. Los totales del lote Go fueron 27 → 26 y todos sus controles incompletos quedaron vacíos.

El siguiente paso es medir una señal de entrada para DANFSe cuando el OCR de página es débil. Cinco capturas WeasyPrint y dos del lote Go quedaron antes del localizador. El diseño puede buscar dos señales independientes en un recorte compacto, con controles DANFE y de otros formatos. La meta es recuperar casos distintos de forma repetible, conservar los aciertos y las abstenciones, y sostener el p95 por debajo de 5 s.

## Reproducir

Preparar los cinco PDF del [generador Go](invoice_number_danfse_photo_holdout.md#reproducir) y las [fuentes históricas](invoice_number_danfse_type_verification.md#reproducir). Se usaron Python 3.12.14, Tesseract 5.5.0, Go 1.26.0, Pillow 13.0.0, OpenCV 5.1.0 y dos CPU en cgroups.

```sh
root="$PWD/private/ml-v4"
out="$root/danfse-photo-holdout"
git checkout 4883f16
mkdir -p "$out/blur-prior"
git archive dbf40cd | tar -x -C "$out/blur-prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python - "$out" "$root" <<'PY'
import json
import sys
from pathlib import Path
from operia.danfse_blur_diagnosis import capture_weasy
from operia.danfse_photo_holdout import MANIFEST, evaluate, load

out, root = map(Path, sys.argv[1:])
go = load(out / "golang", out / "rendered", MANIFEST, include_opposite_perspective=True)
weasy = list(capture_weasy(root))
result = {name: evaluate(tasks, out / "blur-prior", Path.cwd(), 2)
          for name, tasks in (("go", go), ("weasy_blur", weasy))}
(out / "blur-http.json").write_text(json.dumps(result, indent=2) + "\n")
PY
for group in service_transfer regression service_holdout goods_tilt; do
  uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
    --root "$root" --before "$out/blur-prior" --groups "$group" --rounds 1 \
    --output "$out/blur-$group.json"
done
uv run --locked --no-group research python -m operia.danfse_blur_diagnosis \
  --source "$out/golang" --rendered "$out/rendered" --root "$root" --output "$out/blur-diagnosis.json"
OPERIA_VERIFY_LEAN=1 uv run --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_advanced_features.py tests/test_serving.py tests/test_real_invoice.py \
  tests/test_number_pilot_gate.py tests/test_number_role_evidence.py tests/test_number_brazil_locator.py \
  tests/test_number_header_review.py tests/test_session41.py tests/test_external_header_benchmark.py
```
