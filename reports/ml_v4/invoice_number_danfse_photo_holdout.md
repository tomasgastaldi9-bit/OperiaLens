# Validación DANFSe con un generador Go reservado

Se fijaron el código base `67320d4` y el piloto `1026461` antes de medir. El lote usa cinco XML de prueba del repositorio BSD-3-Clause `wevertonj/go-danfse-v2` en la revisión `e9a915d6243ecdc221cb54ec607c09e237062eb2`. Cuatro XML tienen número y uno tiene la casilla vacía. El generador aporta el diseño nacional estándar v2.1 y el especial v1.0. [Generador público](https://github.com/wevertonj/go-danfse-v2/tree/e9a915d6243ecdc221cb54ec607c09e237062eb2) · [Manifiesto fijado](invoice_number_danfse_photo_holdout_manifest.json)

El XML aporta el número y la clave. La capa de texto del PDF identifica su casilla, la tinta visible delimita el número y la transformación aplicada al raster también mueve la caja de referencia. Cada documento se evalúa como PDF, JPEG al 53 % con calidad 32, JPEG con desenfoque gaussiano, JPEG con perspectiva y JPEG al 53 % con ambas degradaciones. El desenfoque usa sigma 1,1 antes de reducir la imagen. Los cuatro documentos con número también tienen un recorte horizontal que corta sus dígitos y deja visible la clave. Se hacen dos rondas por HTTP, con el orden invertido en la segunda y dos solicitudes concurrentes. [Banco reproducible](../../operia/danfse_photo_holdout.py)

Para considerar transferida la mejora, se exige recuperar al menos un JPEG distinto con valor exacto e IoU mínima de 0,35, conservar los aciertos previos, dejar vacíos los controles sin número completo y evitar sugerencias incorrectas. El p95 del lote debe quedar en 5 s o menos. El p95 por perfil se informa como descriptivo debido al tamaño de muestra. Las rondas repiten las mismas capturas.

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
