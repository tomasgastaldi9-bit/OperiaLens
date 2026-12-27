# Transferencia del atajo DANFSe a WeasyPrint

El p95 con WeasyPrint pasó de **5,06 s a 6,99 s**. El perfil registró 0 activaciones del atajo y 20 retornos al encabezado ancho después del recorte compacto en 30 capturas.

## Qué se probó

El atajo del localizador usa la evidencia de un recorte compacto para decidir qué modo probar primero en el encabezado ancho. Se activa cuando una sola segmentación del recorte compacto localiza una casilla DANFSe. Si el modo complementario localiza una casilla superpuesta en el encabezado ancho, las relecturas del número aún deben cumplir la confirmación habitual. [Implementación evaluada](../../operia/number_brazil_locator.py)

Se fijaron cinco PDF de una página renderizados por `helviojunior/danfse` con WeasyPrint. Tres provienen de su repositorio y son variantes de una misma familia de ejemplos. Dos reaprovechan XML del benchmark BrazilFiscalReport para comparar el cambio de renderizado. El port Python implementa la misma plantilla nacional y tiene un ancestro común con el port Node.js presente en la regresión anterior. Esta prueba amplía la evidencia de renderizado de un único formato nacional. [Manifiesto y hashes](invoice_number_danfse_wide_transfer_manifest.json)

Por cada PDF se generaron JPEG a escala 64 % y calidad 42, a escala 53 % y calidad 32, y dos JPEG a escala 64 % y calidad 42 con inclinaciones de −3° y +3°. La rotación amplía el lienzo para conservar el número y los demás rótulos. Se reproyectan las cuatro esquinas de cada caja al lienzo ampliado. El último perfil corta el número y conserva la clave. La evaluación exige el valor exacto y una IoU de al menos 0,35 con la caja principal. Una captura parcial correcta queda vacía.

## Resultados

Se comparó `5baf0b0` con el atajo de `dda8752` en el endpoint con dos workers, dos rondas y la misma entrada por revisión. Se invirtió el orden de revisiones en la segunda ronda. El p95 combina las dos rondas y depende de la carga del entorno. El perfil de OCR se hizo aparte y registra dimensiones, modos y duración de las lecturas. [Resultados por captura](invoice_number_danfse_wide_transfer.json)

| Perfil | Solicitudes por revisión | Aciertos anteriores | Aciertos con atajo |
| --- | ---: | ---: | ---: |
| PDF | 10 | 0 | 0 |
| JPEG 64 % | 10 | 0 | 0 |
| JPEG 53 % | 10 | 0 | 0 |
| JPEG −3° | 10 | 0 | 0 |
| JPEG +3° | 10 | 0 | 0 |
| Recorte incompleto vacío | 10 | 10 | 10 |

El perfil contó 20 capturas con búsqueda compacta y ancha. En 0 de ellas, una sola lectura ancha fue seguida por un resultado con número. El contador usa las dimensiones para distinguir el recorte compacto del ancho y registra si se devolvió el campo, sin guardar el texto del documento. El atajo no se activó en la muestra. La diferencia de p95 observada no se puede atribuir a una ejecución del atajo. Las métricas también registraron mayor latencia en el OCR de página, cuyo código fue el mismo en ambas revisiones.

Pasaron 55 pruebas, incluida la verificación de cajas cerca del borde para las dos inclinaciones. El comparativo cubrió 120 solicitudes HTTP. Los recortes quedaron vacíos en 10 de 10 casos con el candidato. Los números, sus cajas y los demás campos coincidieron en todas las comparaciones. Hubo cero errores HTTP, números incorrectos o confusiones con la clave fiscal.

El diagnóstico directo sobre los cinco PDF identificó una diferencia de rótulo. WeasyPrint imprime «Número do DPS». La regla vigente busca «Número da DPS», así que puede extender la casilla hasta «Emitente» e incluir texto de otra fila. En una prueba aislada se permitió «da» o «do» como límite de la casilla. Con OCR PSM 11 sobre el 18,2 % superior ampliado 2× con Lanczos, a 300 dpi, y la relectura habitual del número, se pasó de 0/5 a 5/5 con valor exacto e IoU de al menos 0,35. El piloto conserva la regla publicada. El siguiente paso es validar el cambio de rótulo por HTTP en PDF y JPEG con la regresión existente y volver a medir el rendimiento.

## Reproducir

Clonar `https://github.com/helviojunior/danfse.git` en `brazil-external/sources/helvio` bajo la raíz de datos y fijar `bcb60f5ea1b3f972360d4f15819ebd5d823812d8`. Preparar el [checkout de BrazilFiscalReport](invoice_number_brazil_external.md#reproducir) de la revisión `280fe4be5568138961852ae6756c3cc8d00a2d89` en la misma raíz. El manifest verifica el SHA-256 de los XML y del raster del PDF. El renderizado de referencia usó Python 3.12.14, Pango 1.56.3, HarfBuzz 10.2.0 y Liberation Sans 2.1.5. El comparativo usó Pillow 13.0.0, OpenCV 5.1.0, Tesseract 5.5.0 y dos CPU en cgroups.

```sh
root="$PWD/private/ml-v4"
out="$root/danfse-transfer"
mkdir -p "$out/prior" "$out/helvio"
uv run --no-project --isolated --python 3.12 \
  --with "$root/brazil-external/sources/helvio" \
  --with 'weasyprint==70.0' --with 'pydyf==0.13.0' --with 'lxml==6.2.1' --with 'jinja2==3.1.6' \
  --with 'segno==1.6.6' --with 'fonttools==4.69.1' --with 'Pillow==13.0.0' \
  --with 'tinycss2==1.5.1' --with 'cssselect2==0.10.1' --with 'cffi==2.1.1' \
  --with 'tinyhtml5==2.1.0' --with 'pyphen==0.19.0' \
  python - "$root" "$out/helvio" <<'PY'
from pathlib import Path
import sys
from danfse import generate

root, output = map(Path, sys.argv[1:])
sources = root / "brazil-external/sources"
fixtures = sources / "fiscalreport/tests/fixtures/danfse"
inputs = [*sorted((sources / "helvio/tests/fixtures").glob("*.xml")),
          fixtures / "nfse_test_hom.xml", fixtures / "nfse_rtc_valid.xml"]
for xml in inputs:
    (output / f"{xml.stem}.pdf").write_bytes(generate(xml.read_bytes()))
PY
git archive 5baf0b0 | tar -x -C "$out/prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$root" --before "$out/prior" --groups service_transfer --output "$out/http.json"
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$root" --profile --groups service_transfer --output "$out/profile.json"
```
