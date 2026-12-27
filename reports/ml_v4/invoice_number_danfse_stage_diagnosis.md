# Diagnóstico por etapa para JPEG DANFSe

Se trazaron los 20 JPEG de WeasyPrint. La pérdida más frecuente fue **15 de 19 abstenciones** en la lectura de rótulos.

## Método

Se trazó la inferencia de `4b52035` en el perfil OCR del piloto brasileño. El banco registra señales del OCR de página, presencia de rótulos en los escaneos de encabezado, regiones propuestas, aislamiento de palabra y relecturas. Usa el localizador y los umbrales del piloto. Los datos guardados son resultados de comparación, modos de OCR y estados de cada etapa. [Banco de diagnóstico](../../operia/danfse_stage_benchmark.py)

Para asignar una etapa a cada abstención se usa la evidencia de todas las búsquedas de esa captura. «Rótulos» significa que ningún escaneo reunió el título, el número NFS-e y sus rótulos geométricos requeridos. «Localización» indica que hubo una señal suficiente o una región, pero ningún recorte reintentado cubrió al menos el 80 % de la caja anotada. «Aislamiento» significa que una región cubría la caja, pero el piloto rechazó el recorte de la palabra. «Confirmación» exige que el recorte se haya aislado y que el número no haya sido corroborado. Si corresponde se informa un fallo de OCR o una omisión del piloto por separado.

El control con caja anotada intenta la relectura habitual después de añadir márgenes fijos relativos a la altura del número. Un acierto exige valor exacto e IoU de al menos 0,35. Este control usa información disponible solo en el benchmark. Un éxito muestra que la relectura puede recuperar el número con otro recorte. Una abstención también puede depender de los márgenes del control y de la calidad de la imagen.

Las capturas se regeneraron desde los manifiestos originales. WeasyPrint aporta cinco documentos con PDF, JPEG moderado, JPEG fuerte, giro de cada signo y recorte incompleto. La regresión DANFSe contiene tres documentos de BrazilFiscalReport y uno del port Node.js de Abricio. [Manifiesto WeasyPrint](invoice_number_danfse_wide_transfer_manifest.json) · [Manifiesto de regresión](invoice_number_brazil_external_manifest.json)

## Resultados

| WeasyPrint | Capturas | Correctas | Rótulos | Casilla | Aislamiento | Confirmación | Otras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PDF | 5 | 5 | 0 | 0 | 0 | 0 | 0 |
| JPEG 64 % | 5 | 1 | 3 | 0 | 1 | 0 | 0 |
| JPEG 53 % | 5 | 0 | 2 | 0 | 2 | 1 | 0 |
| JPEG −3° | 5 | 0 | 5 | 0 | 0 | 0 | 0 |
| JPEG +3° | 5 | 0 | 5 | 0 | 0 | 0 | 0 |
| Recorte incompleto | 5 | 5 | 0 | 0 | 0 | 0 | 0 |

El control de caja de referencia confirmó **0 de 19 JPEG pendientes**. Se abstuvo en 19 y produjo 0 sugerencias fuera del criterio de acierto. Las decisiones de las 46 capturas coincidieron con el comparativo HTTP anterior. Pasaron las 56 pruebas seleccionadas de serving, localización y construcción del benchmark.

En las 15 abstenciones por rótulos, el título DANFSe se reconoció en al menos un escaneo. El rótulo vecino a la derecha faltó en la fila del número en las 15, la clave sobre el número en 12 y el rótulo del número en siete. Los conteos pueden coincidir en una captura. En la regresión, los cuatro JPEG moderados se confirmaron. Entre los cuatro JPEG fuertes hubo dos fallos de localización, uno de rótulos y uno de confirmación.

La prueba aislada estimó la corrección con el algoritmo de inclinación que ya usa el OCR y ejecutó el localizador directamente sobre cada JPEG inclinado, con la misma ruta DANFSe en ambos brazos. La firma de rótulos y la casilla se recuperaron en 10/10 capturas, frente a 0/10 con el raster original. El número exacto con IoU de al menos 0,35 pasó de 0/10 a 8/10 tras proyectar la caja al raster original. La prueba usa capturas de ±3° de cinco documentos y ejecuta el localizador aislado del endpoint.

El siguiente paso es integrar la corrección de inclinación en el localizador DANFSe y validar por HTTP la reproyección de la caja, las abstenciones ante recortes y la latencia. El JPEG fuerte sin inclinación requiere un control separado de preprocesado del encabezado y de la palabra.

## Reproducir

Preparar los documentos públicos de [WeasyPrint](invoice_number_danfse_wide_transfer.md#reproducir) y la [regresión DANFSe](invoice_number_brazil_external.md#reproducir). Se usaron Python 3.12.14, Tesseract 5.5.0, Pillow 13.0.0 y OpenCV 5.1.0. La traza es local y secuencial, así que esta prueba mide cobertura por etapa. Los tiempos de extremo a extremo se consultan en el [comparativo HTTP anterior](invoice_number_danfse_dps_boundary.md).

```sh
root="$PWD/private/ml-v4"
mkdir -p "$root/danfse-stage"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.danfse_stage_benchmark \
  --root "$root" --output "$root/danfse-stage/stages.json"
uv run --locked --no-group research python -m operia.danfse_stage_benchmark \
  --root "$root" --orientation-probe --output "$root/danfse-stage/orientation.json"
```

[Traza por captura](invoice_number_danfse_stage_diagnosis.json)
