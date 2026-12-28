# Aislamiento de la línea de número en DANFSe con perspectiva

Los JPEG con perspectiva simple pasaron de **0/4 a 4/4** en ambas rondas Go. El p95 del lote ampliado se mantuvo en **4,66 s**.

## Diagnóstico e implementación

El localizador ya disponía de una casilla para los cuatro JPEG con perspectiva simple, pero el recorte rectangular podía abarcar tinta de una fila inferior. En un ensayo aislado sobre las cuatro casillas se comparó la primera banda de tinta en el JPEG con la misma banda tras una corrección vertical local. La corrección se estimó con la pendiente de los rótulos vecinos y la evidencia se proyectó con la matriz inversa. Se confirmaron los cuatro números en ambos brazos. El piloto usa la banda en los píxeles de entrada, lo que evita introducir interpolación en la lectura y conserva la misma proyección de evidencia que usa el localizador. [Localizador](../../operia/number_brazil_locator.py)

La ruta se activa en JPEG verticales de hasta 1.200 píxeles de ancho, fuera de la ruta compacta de JPEG angostos y sin giro correctivo de página. Exige una casilla DANFSe válida y dos rótulos vecinos que corroboren la dirección de la inclinación de la fila. La lectura de la banda se intenta solo si falló el aislamiento corriente. El primer grupo de tinta debe aparecer justo debajo del rótulo, quedar separado por dos filas blancas y respetar los márgenes. El número y su ubicación deben coincidir entre una lectura en gris y otra binarizada. Se intenta una sola banda por documento y continúa vigente el plazo compartido de recuperación. Si ambos modos compactos terminan sin región, el escaneo ancho empieza por el modo de bloque (PSM 6). Una confirmación permite terminar. Si falla, se intenta el otro modo. [Pruebas de pendiente y fallback](../../tests/test_number_brazil_locator.py)

## Comparación HTTP

Se compararon `eb1f4f8` y `cbaeb05` con dos workers. El lote Go incluyó las 29 capturas anteriores y nueve variantes nuevas de los mismos documentos. Se reflejó horizontalmente la transformación de perspectiva para obtener una pendiente de signo contrario. Cinco variantes muestran la página completa, incluida la casilla vacía de origen. Cuatro variantes recortan la palabra y conservan la clave fiscal. Se repitió el lote ampliado con orden de ejecución invertido. Cada acierto requiere número exacto e IoU de al menos 0,35 con la caja en el JPEG enviado. [Banco de capturas](../../operia/danfse_photo_holdout.py) · [Datos por solicitud](invoice_number_danfse_perspective_band.json)

| Lote | Solicitudes por revisión | Correctos antes → después | p95 antes → después |
| --- | ---: | ---: | ---: |
| Go ampliado | 76 | 18 → 28 | 4,66 s → 4,66 s |
| WeasyPrint | 30 | 17 → 17 | 4,66 s → 4,66 s |
| Regresión mixta | 32 | 18 → 18 | 3,76 s → 3,63 s |
| BrazilFiscalReport reservado | 16 | 5 → 5 | 4,66 s → 4,43 s |
| DANFE inclinados | 8 | 0 → 0 | 4,21 s → 4,52 s |

Se compararon 324 solicitudes HTTP y pasaron 72 pruebas. En perspectiva simple, los pares antes y después fueron 0/4 → 4/4 y 0/4 → 4/4. En perspectiva opuesta fueron 3/4 → 4/4 y 3/4 → 4/4. En las variantes con perspectiva y desenfoque fueron 0/4 → 0/4 y 0/4 → 0/4. Los 28 controles Go quedaron vacíos. Se conservaron los aciertos y las abstenciones de control en todos los lotes. Hubo cero errores HTTP, sugerencias incorrectas o confusiones de identificador. Los demás campos coincidieron.

El primer candidato (`428f6cf`) recuperó 3 de 4 JPEG con perspectiva simple en cada ronda. El caso especial agotó el plazo, y en una ronda se perdió un acierto con perspectiva opuesta. La traza mostró que solo el modo de bloque del encabezado ancho encontraba esa casilla. Priorizar ese modo tras los dos escaneos compactos vacíos ahorra el escaneo ancho anterior cuando el número se confirma.

El siguiente paso es recuperar la localización en las capturas que combinan perspectiva y desenfoque. La traza previa registró pérdidas de rótulos y casos que nunca entraron a la ruta brasileña. Conviene comparar un realce del encabezado compacto con la lectura actual y mantener un lote reservado con otros generadores o nuevas degradaciones. Las variantes de perspectiva de este lote comparten los mismos cinco documentos.

## Reproducir

Preparar los cinco PDF del [generador Go](invoice_number_danfse_photo_holdout.md#reproducir) y las [fuentes de regresión](invoice_number_danfse_type_verification.md#reproducir). Se usaron Python 3.12.14, Tesseract 5.5.0, Go 1.26.0, Pillow 13.0.0, OpenCV 5.1.0 y dos CPU en cgroups.

```sh
root="$PWD/private/ml-v4"
out="$root/danfse-photo-holdout"
git checkout cbaeb05
mkdir -p "$out/perspective-prior"
git archive eb1f4f8 | tar -x -C "$out/perspective-prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python - "$out" <<'PY'
import json
import sys
from pathlib import Path
from operia.danfse_photo_holdout import MANIFEST, evaluate, load

out = Path(sys.argv[1])
tasks = load(out / "golang", out / "rendered", MANIFEST, include_opposite_perspective=True)
report = evaluate(tasks, out / "perspective-prior", Path.cwd(), 2)
(out / "perspective-http.json").write_text(json.dumps(report, indent=2) + "\n")
PY
for group in service_transfer regression service_holdout goods_tilt; do
  uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
    --root "$root" --before "$out/perspective-prior" --groups "$group" --rounds 1 \
    --output "$out/perspective-$group.json"
done
OPERIA_VERIFY_LEAN=1 uv run --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_advanced_features.py tests/test_serving.py tests/test_real_invoice.py \
  tests/test_number_pilot_gate.py tests/test_number_role_evidence.py tests/test_number_brazil_locator.py \
  tests/test_number_header_review.py tests/test_session41.py tests/test_external_header_benchmark.py
```
