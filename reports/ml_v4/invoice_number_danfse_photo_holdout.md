# Validación DANFSe con un generador Go reservado

Se fijaron el código base `67320d4` y el piloto `1026461` antes de medir. El lote usa cinco XML de prueba del repositorio BSD-3-Clause `wevertonj/go-danfse-v2` en la revisión `e9a915d6243ecdc221cb54ec607c09e237062eb2`. Cuatro XML tienen número y uno tiene la casilla vacía. El generador aporta el diseño nacional estándar v2.1 y el especial v1.0. [Generador público](https://github.com/wevertonj/go-danfse-v2/tree/e9a915d6243ecdc221cb54ec607c09e237062eb2) · [Manifiesto fijado](invoice_number_danfse_photo_holdout_manifest.json)

El XML aporta el número y la clave. La capa de texto del PDF identifica su casilla, la tinta visible delimita el número y la transformación aplicada al raster también mueve la caja de referencia. Cada documento se evalúa como PDF, JPEG al 53 % con calidad 32, JPEG con desenfoque gaussiano, JPEG con perspectiva y JPEG al 53 % con ambas degradaciones. El desenfoque usa sigma 1,1 antes de reducir la imagen. Los cuatro documentos con número también tienen un recorte horizontal que corta sus dígitos y deja visible la clave. Se hacen dos rondas por HTTP, con el orden invertido en la segunda y dos solicitudes concurrentes. [Banco reproducible](../../operia/danfse_photo_holdout.py)

Para considerar transferida la mejora, se exige recuperar al menos un JPEG distinto con valor exacto e IoU mínima de 0,35, conservar los aciertos previos, dejar vacíos los controles sin número completo y evitar sugerencias incorrectas. El p95 del lote debe quedar en 5 s o menos. El p95 por perfil se informa como descriptivo debido al tamaño de muestra. Las rondas repiten las mismas capturas.

## Resultados

**El piloto quedó por debajo del criterio fijado para este lote.** Se recuperaron dos JPEG distintos y se conservaron los aciertos previos sin sugerencias incorrectas.

| Perfil | Solicitudes por revisión | Aciertos antes → después | Abstenciones correctas antes → después | p95 antes → después |
| --- | ---: | ---: | ---: | ---: |
| PDF | 10 | 8 → 8 | 2 → 2 | 6,28 s → 7,00 s |
| JPEG al 53 % | 10 | 0 → 4 | 2 → 2 | 4,67 s → 5,87 s |
| Desenfoque | 10 | 0 → 0 | 2 → 2 | 5,83 s → 7,26 s |
| Perspectiva | 10 | 0 → 0 | 2 → 2 | 6,15 s → 7,66 s |
| Perspectiva y desenfoque al 53 % | 10 | 0 → 0 | 2 → 2 | 4,14 s → 5,28 s |
| Recorte parcial | 8 | 0 → 0 | 8 → 8 | 0,77 s → 0,80 s |
| Total | 58 | 8 → 12 | 18 → 18 | 6,10 s → 7,00 s |

Se completaron 116 intentos HTTP sobre 29 entradas distintas. El piloto dejó vacíos 18/18 controles negativos frente a 18/18 en la base. Hubo 0 sugerencias incorrectas y 0 errores HTTP en las 58 solicitudes del piloto. [Resultados por solicitud](invoice_number_danfse_photo_holdout.json)

Los dos aciertos adicionales en JPEG al 53 % corresponden a una captura de la plantilla estándar y otra de la especial. Se repitieron en ambas rondas. Los cuatro PDF con número se resolvieron en ambas revisiones, con las mismas cajas y los mismos valores. En desenfoque, perspectiva y su combinación hubo 0 de 4 aciertos por perfil y por ronda.

El p95 por ronda del lote pasó de 6,15 s a 7,26 s y de 5,90 s a 6,07 s. Ambos brazos superaron 5 s. Entre las solicitudes lentas hay PDF y JPEG al 64 %, fuera de la ruta nueva para JPEG angostos. En la primera ronda también subió el p95 del OCR de página. El comparativo mide el tiempo total de las rutas y deja abierta la atribución del aumento. Los casos de texto largo concentran las solicitudes más lentas.

La traza local de las 14 abstenciones con número visible coincidió con HTTP. Los cuatro JPEG con perspectiva simple llegaron a una casilla y fallaron al aislar la palabra. En desenfoque simple, tres fallaron al ubicar la casilla y uno al leer los rótulos. En la combinación de perspectiva y desenfoque, dos perdieron rótulos y dos quedaron fuera de la ruta brasileña. Los dos JPEG al 53 % restantes fallaron al confirmar el número. [Trazador por etapa](../../operia/danfse_stage_benchmark.py)

El siguiente paso es medir el tiempo consumido por el OCR de página y cada relectura en el documento largo, y probar un presupuesto de recuperación referido al inicio de la solicitud. El objetivo es conservar los seis aciertos por ronda y las abstenciones correctas mientras se lleva el p95 del lote al límite de 5 s. La perspectiva merece después una prueba aislada en la etapa de aislamiento, donde la traza ubicó el fallo. Este lote debe conservarse como referencia fija y cualquier cambio posterior debe validarse también en capturas nuevas.

Pasaron 61 pruebas del conjunto de serving y extracción. Una segunda generación reprodujo las 29 anotaciones y los hashes de los 24 JPEG. El lote usa cinco documentos de prueba sintéticos y dos plantillas de un solo generador.

## Reproducir

Con Go 1.26.0, clonar y fijar la revisión del generador. Regenerar los cinco documentos a partir de los XML indicados en el manifiesto. El banco comprueba los hashes de XML y del raster del PDF, y extrae los dos commits mediante `git archive`.

```sh
out="$PWD/private/ml-v4/danfse-photo-holdout"
mkdir -p "$out/rendered"
git clone https://github.com/wevertonj/go-danfse-v2.git "$out/golang"
git -C "$out/golang" checkout e9a915d6243ecdc221cb54ec607c09e237062eb2
cat > "$out/render.go" <<'GO'
package main

import (
    "log"
    "os"
    "path/filepath"
    "strings"

    danfse "github.com/wevertonj/go-danfse-v2"
)

func main() {
    out := os.Args[1]
    renderer := danfse.NewDanfseRenderer()
    for _, src := range os.Args[2:] {
        xml, err := os.ReadFile(src)
        if err != nil {
            log.Fatal(err)
        }
        pdf, err := renderer.Render(xml)
        if err != nil {
            log.Fatalf("%s: %v", src, err)
        }
        name := strings.TrimSuffix(filepath.Base(src), ".xml") + ".pdf"
        if err := os.WriteFile(filepath.Join(out, name), pdf, 0o600); err != nil {
            log.Fatal(err)
        }
    }
}
GO
(
  cd "$out/golang"
  go run "$out/render.go" "$out/rendered" \
    testdata/mock_danfse.xml testdata/mock_danfse_minimo.xml \
    testdata/mock_danfse_textos_longos.xml testdata/nfse_v102_especial.xml testdata/nfse_v102_padrao.xml
)
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.danfse_photo_holdout \
  --source "$out/golang" --rendered "$out/rendered" --output "$out/http.json"
```

Para reproducir la traza de los casos con número visible que quedaron vacíos en la primera ronda, ejecutar después del comparativo.

```sh
uv run --locked --no-group research python - "$out" <<'PYTRACE'
import json
import sys
from pathlib import Path

from operia.danfse_photo_holdout import MANIFEST, load
from operia.danfse_stage_benchmark import trace
from operia.invoice_inference import artifacts

root = Path(sys.argv[1])
report = json.loads((root / "http.json").read_text())
misses = {
    (row["id"], row["profile"])
    for row in report["rounds"][0]["rows"]
    if row["after"]["outcome"] == "abstained"
}
artifacts("logistic")
for capture, truth in load(root / "golang", root / "rendered", MANIFEST):
    if (truth["id"], truth["profile"]) in misses:
        row = trace(capture, truth)
        print(row["id"], row["profile"], row["outcome"], row["first_loss"])
PYTRACE
```
