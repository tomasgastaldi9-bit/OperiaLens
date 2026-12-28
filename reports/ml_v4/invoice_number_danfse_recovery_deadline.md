# Presupuesto de recuperación y latencia DANFSe

El p95 del lote Go pasó de **7,14 s a 4,66 s**. Se conservaron los **6 aciertos en cada ronda**.

En el PDF largo, una traza de referencia midió 2,86 s de OCR de página y 1,32 s de relecturas Tesseract. Quedaron unos 2,00 s de procesamiento adicional. El perfil de CPU mostró que el cálculo de características recorría candidatos del mismo campo para cada candidato. El cambio ordena costos, confianzas y posiciones una vez por campo y consulta rangos con búsqueda binaria. Para el costo del mejor valor distinto basta con los dos valores distintos de menor costo. La prueba conserva comparaciones estrictas en los bordes y el tratamiento de empates. [Cálculo de características](../../operia/advanced_features.py) · [Pruebas de equivalencia](../../tests/test_advanced_features.py)

La comparación exacta produjo las mismas características en 500 páginas del banco congelado con 18.073 candidatos y en 3.035 candidatos del PDF largo. En tres mediciones sobre estos últimos, el cálculo pasó de 1,84–2,04 s a 0,053–0,071 s. Estas mediciones aíslan el cálculo de características en memoria. El comparativo HTTP incluye decodificación, OCR, predicción y recuperación.

El piloto brasileño comparte un plazo de 4,6 s desde el inicio de inferencia entre el localizador de encabezado genérico y el brasileño. Si se agota antes de confirmar un número, la recuperación se abstiene. Para PDF con título DANFSe inequívoco y una casilla identificable a partir del OCR de página, se intenta primero la doble lectura de la palabra y se conserva la búsqueda habitual si el intento falla. El plazo acota las relecturas. El OCR inicial y el tiempo de HTTP pueden superar esa cifra. [Entrada de la regla](../../operia/invoice_inference.py) · [Localizador](../../operia/number_brazil_locator.py)

## Comparación por HTTP

Se compararon `4e239c3` y `0b44559` con dos workers y las mismas capturas. Se ejecutaron dos rondas Go con el orden invertido y una ronda para cada control histórico. Cada acierto requiere número exacto e IoU mínima de 0,35 con la caja original. El lote Go se usó para localizar el costo, así que esta repetición mide el efecto del cambio sobre la referencia conocida. [Resultados por solicitud](invoice_number_danfse_recovery_deadline.json)

| Lote | Solicitudes por revisión | Correctos antes → después | p95 antes → después |
| --- | ---: | ---: | ---: |
| Go reservado | 58 | 12 → 12 | 7,14 s → 4,66 s |
| WeasyPrint | 30 | 17 → 17 | 4,72 s → 4,65 s |
| Regresión mixta | 32 | 18 → 18 | 4,24 s → 4,10 s |
| BrazilFiscalReport reservado | 16 | 5 → 5 | 4,79 s → 4,57 s |
| DANFE inclinados | 8 | 0 → 0 | 4,24 s → 4,01 s |

Se ejecutaron 288 solicitudes HTTP y pasaron 69 pruebas. El p95 del candidato en las rondas Go fue 4,66 s y 4,66 s. Se conservaron los aciertos y las abstenciones de control en todos los lotes. Hubo cero errores HTTP, sugerencias incorrectas o confusiones de identificador. Los demás campos coincidieron.

El PDF de texto largo pasó de 7,53 s a 4,10 s en la primera ronda y de 6,12 s a 3,09 s en la segunda. Ambas comparaciones conservaron el número y la caja exacta. En el JPEG con perspectiva del mismo documento, el tiempo pasó de 7,50 s a 4,66 s y de 6,23 s a 4,66 s. Esa variante siguió absteniéndose.

El siguiente paso es aislar por qué se rechazan los cuatro JPEG con perspectiva simple. La traza anterior ubicó el fallo después de localizar la casilla. Se puede ensayar la rectificación del recorte de esa casilla y comparar la evidencia reproyectada en capturas nuevas, con el mismo límite de p95 y los controles de abstención.

## Reproducir

Preparar las cinco facturas del [generador Go](invoice_number_danfse_photo_holdout.md#reproducir) y las [fuentes de la regresión](invoice_number_danfse_type_verification.md#reproducir). Se usaron Python 3.12.14, Tesseract 5.5.0, Go 1.26.0, Pillow 13.0.0, OpenCV 5.1.0 y dos CPU en cgroups.

```sh
root="$PWD/private/ml-v4"
out="$root/danfse-photo-holdout"
git checkout 0b44559
mkdir -p "$out/latency-prior"
git archive 4e239c3 | tar -x -C "$out/latency-prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python - "$out" <<'PY'
import json
import sys
from pathlib import Path
from operia.danfse_photo_holdout import MANIFEST, evaluate, load

out = Path(sys.argv[1])
tasks = load(out / "golang", out / "rendered", MANIFEST)
result = evaluate(tasks, out / "latency-prior", Path.cwd(), 2)
(out / "latency-http.json").write_text(json.dumps(result, indent=2) + "\n")
PY
for group in service_transfer regression service_holdout goods_tilt; do
  uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
    --root "$root" --before "$out/latency-prior" --groups "$group" --rounds 1 \
    --output "$out/latency-$group.json"
done
OPERIA_VERIFY_LEAN=1 uv run --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_advanced_features.py tests/test_serving.py tests/test_real_invoice.py \
  tests/test_number_pilot_gate.py tests/test_number_role_evidence.py tests/test_number_brazil_locator.py \
  tests/test_number_header_review.py tests/test_session41.py tests/test_external_header_benchmark.py
```

La equivalencia y los tiempos de las características se pueden verificar con los mismos candidatos antes y después. El PDF largo se pasa una vez por OCR para fijar la entrada de ambos cálculos.

```sh
uv run --locked --no-group research python - "$out" <<'PY'
import gzip
import json
import runpy
import sys
from pathlib import Path
from time import perf_counter

from operia.advanced_features import derive
from operia.audit_candidates import candidates
from operia.danfse_photo_holdout import MANIFEST, load
from operia.invoice_io import route

out = Path(sys.argv[1])
previous = runpy.run_path(str(out / "latency-prior/operia/advanced_features.py"))["derive"]


def compare(tokens, proposed):
    inputs = [
        dict(field=c["field"], value=c["value"], corrected_box=c["corrected_box"],
             confidence=c["features"]["mean_confidence"])
        for c in proposed
    ]
    start = perf_counter()
    old = list(previous(tokens, inputs))
    split = perf_counter()
    new = list(derive(tokens, inputs))
    end = perf_counter()
    assert old == new
    return len(inputs), split - start, end - split


pages = json.loads(gzip.decompress(Path("reports/session41/pilot_v2_pages.json.gz").read_bytes()))
print(len(pages), sum(compare(page["ocr"]["tokens"], page["candidates"])[0] for page in pages))
tasks = load(out / "golang", out / "rendered", MANIFEST)
pdf = next(raw for raw, truth in tasks
           if truth["id"] == "mock_danfse_textos_longos" and truth["profile"] == "pdf")
tokens = route(pdf, "ocr", inspect_text=False)["tokens"]
proposed = candidates(tokens)
for _ in range(3):
    print(compare(tokens, proposed))
PY
```
