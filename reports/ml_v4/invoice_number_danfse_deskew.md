# Corrección de inclinación en el localizador DANFSe

En los JPEG inclinados de WeasyPrint, los aciertos con número y evidencia pasaron de **0/20 a 12/20**. El p95 de todas las variantes WeasyPrint pasó de **3,78 s a 3,91 s**.

## Implementación

El OCR de página ya estima un ángulo y construye la matriz que corrige el raster. Para JPEG del piloto con una inclinación estimada de al menos 2° y un encabezado DANFSe inequívoco en las coordenadas corregidas, se reutiliza esa matriz para probar primero el localizador sobre la imagen enderezada. El umbral evita abrir esta ruta para inclinaciones estimadas de ±1°. La evidencia del número se transforma con la matriz inversa usando las cuatro esquinas y se normaliza a la imagen original. Si la caja reproyectada queda fuera de la imagen o demasiado cerca del borde derecho, se descarta. El control de identificadores competidores recibe la caja reproyectada. [Invocación del piloto](../../operia/invoice_inference.py) · [Localizador y reproyección](../../operia/number_brazil_locator.py)

La ruta original puede reintentarse si la detección corregida no produce un resultado válido y queda tiempo en el presupuesto de la búsqueda. Las dos rutas comparten el mismo plazo. El campo aún requiere la relectura con confirmación de valor y evidencia. Las imágenes con una estimación errónea o con rótulos ilegibles después del enderezado pueden gastar parte del presupuesto en el primer intento. [Prueba de reproyección y plazo compartido](../../tests/test_number_brazil_locator.py)

## Evaluación HTTP

Se compararon `707a200` y `dd51a72` con dos workers, mismos hashes de captura y una revisión por ejecución. El lote WeasyPrint se ejecutó dos veces con el orden de revisiones invertido. La regresión mixta y el lote DANFSe reservado se ejecutaron una vez por revisión. Se requiere número exacto e IoU de al menos 0,35 con la caja anotada en las coordenadas originales. Un recorte incompleto debe devolver el campo vacío. [Manifiesto de WeasyPrint](invoice_number_danfse_wide_transfer_manifest.json) · [Resultados por captura](invoice_number_danfse_deskew.json)

| Lote | Solicitudes por revisión | p95 anterior | p95 candidato | Números correctos |
| --- | ---: | ---: | ---: | ---: |
| WeasyPrint | 60 | 3,78 s | 3,91 s | 12 → 24 |
| Regresión mixta | 32 | 3,62 s | 3,57 s | 15 → 15 |
| DANFSe reservado anterior | 16 | 3,60 s | 3,66 s | 3 → 3 |

| Perfil WeasyPrint | Solicitudes por revisión | Antes | Después |
| --- | ---: | ---: | ---: |
| PDF | 10 | 10 | 10 |
| JPEG 64 % | 10 | 2 | 2 |
| JPEG 53 % | 10 | 0 | 0 |
| JPEG −3° | 10 | 0 | 6 |
| JPEG +3° | 10 | 0 | 6 |
| Recorte incompleto vacío | 10 | 10 | 10 |

En JPEG inclinados se midió 0/10 → 6/10 y 0/10 → 6/10 en las dos rondas sobre las mismas diez capturas.

Pasaron 57 pruebas. En 216 solicitudes HTTP se conservaron los aciertos anteriores y todos los recortes incompletos quedaron vacíos. No hubo errores HTTP, sugerencias incorrectas ni confusiones con la clave o el recibo. Los demás campos coincidieron. Los números y las cajas de ambos lotes de regresión también coincidieron.

El estimador devolvió el ángulo correctivo esperado para los diez JPEG inclinados. Tres capturas quedaron fuera de la ruta corregida porque el OCR de página no identificó un título DANFSe inequívoco. Dos de esas tres se habían confirmado en la prueba aislada, que ya conocía el tipo de documento. El siguiente paso es ensayar una segunda verificación de tipo sobre el encabezado corregido para esos casos ambiguos, conservando el límite de latencia y la comprobación geométrica del número.

## Reproducir

Preparar las fuentes de [WeasyPrint](invoice_number_danfse_wide_transfer.md#reproducir), [regresión mixta](invoice_number_brazil_external.md#reproducir) y [DANFSe reservado](invoice_number_danfse_latency.md#reproducir). Se usaron Python 3.12.14, Tesseract 5.5.0, OpenCV 5.1.0, Pillow 13.0.0 y dos CPU en cgroups.

```sh
root="$PWD/private/ml-v4"
out="$root/danfse-deskew"
mkdir -p "$out/prior"
git archive 707a200 | tar -x -C "$out/prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$root" --before "$out/prior" --groups service_transfer --rounds 2 \
  --output "$out/service_transfer.json"
for group in regression service_holdout; do
  uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
    --root "$root" --before "$out/prior" --groups "$group" --rounds 1 --output "$out/$group.json"
done
OPERIA_VERIFY_LEAN=1 uv run --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py tests/test_number_pilot_gate.py \
  tests/test_number_role_evidence.py tests/test_number_brazil_locator.py tests/test_session41.py \
  tests/test_external_header_benchmark.py
```
