# Confirmación del número DANFE y DANFSe en JPEG degradado

El piloto anterior recuperó 1 de 12 números en JPEG degradado. La revisión de los fallos mostró que el OCR podía leer los dígitos en la primera pasada del recorte y agregar signos en la segunda. [Línea de base](invoice_number_brazil_worker.md)

La variante conserva la primera lectura del recorte gris con Tesseract PSM 7 y la confirmación habitual PSM 8. En un JPEG, si las rutas habituales se abstienen y PSM 8 carece de un número válido, permite una confirmación adicional con binarización de Otsu y PSM 10. La primera lectura debe tener al menos 70 puntos de confianza OCR y la nueva confirmación al menos 55. Las dos deben coincidir en texto y caja. Un número válido discrepante en PSM 8 impide usar esta recuperación. Se conservan los límites de tiempo, la verificación del formato y la protección de los bordes del piloto.

## Selección en desarrollo

La tanda de desarrollo contiene 30 capturas JPEG de seis diseños anteriores. Hay 18 números presentes y 12 controles con el campo vacío o rótulos competidores. Se conservó el primer OCR del recorte y se cambió solo el preprocesado y el modo de la confirmación.

| Confirmación de la prueba aislada | Aciertos de 18 | Sugerencias incorrectas |
| --- | ---: | ---: |
| Gris habitual, PSM 8 | 3 | 0 |
| Gris, PSM 10 | 9 | 0 |
| Autocontraste, PSM 10 | 9 | 0 |
| Enfoque, PSM 10 | 9 | 0 |
| Otsu, PSM 10 | 8 | 0 |

Se eligió Otsu para que la confirmación use una representación binaria distinta del recorte gris de la primera lectura. La configuración que llega al worker conserva la confirmación habitual y añade Otsu únicamente como respaldo de los casos que se abstienen.

## Validación reservada por HTTP

El protocolo se congeló en `ab4f3d9`. Se ejecutaron dos instancias de Uvicorn con el piloto brasileño activo y con la confirmación JPEG desactivada o activada. Se usaron dos workers y hasta dos solicitudes simultáneas. El tiempo incluye enviar el documento y recibir la respuesta completa de `/v1/extract`.

Se midieron 184 solicitudes sobre 92 entradas. El lote incluye seis diseños sintéticos nuevos, los dos ejemplos públicos de NFePHP y seis ejemplos en inglés. Hubo 18 números en JPEG degradados y 24 controles JPEG con recortes, números ausentes o etiquetas competidoras. Los 84 hashes de imágenes sintéticas difieren de los del lote de desarrollo.

| JPEG reservado | Confirmación habitual | Con confirmación adicional |
| --- | ---: | ---: |
| 64 %, calidad 42 | 5/6 | 6/6 |
| 59 %, calidad 37 | 5/6 | 6/6 |
| 53 %, calidad 32 | 1/6 | 4/6 |
| Total | 11/18 | 16/18 |

Se recuperaron 5 números adicionales con evidencia, dos de DANFE y tres de DANFSe. Hubo cero sugerencias incorrectas nuevas, cero confusiones con claves de acceso y cero propuestas nuevas en los recortes truncados. Las decisiones previas y los demás campos coincidieron en ambas ejecuciones. Los dos ejemplos públicos conservaron su número.

El p95 de todas las solicitudes pasó de 0,83 a 0,86 s. En los JPEG con número esperado pasó de 0,73 a 0,90 s. La solicitud más lenta con la confirmación activa tardó 2,35 s. El lote de desarrollo, repetido por HTTP con la política final, pasó de 3 a 8 números correctos de 18.

## Reproducir

Usar Python 3.12.14, Pillow 13.0.0, Tesseract 5.5.0 con inglés y las fuentes DejaVu Sans y Serif. Preparar los ejemplos brasileños con el [manifiesto y procedimiento anteriores](invoice_number_locales.md#reproducir). Los lotes sintéticos se generan en memoria.

```sh
out=private/ml-v4/brazil-jpeg
mkdir -p "$out"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_brazil_jpeg_benchmark \
  --development --screen --public-root private/ml-v4/number-locales/public \
  --output "$out/screen.json"

uv run --locked --no-group research python -m operia.number_brazil_jpeg_benchmark \
  --check --public-root private/ml-v4/number-locales/public --output "$out/reserved.json"
```

Pasaron 37 pruebas Python de inferencia y serving. [Resultados por captura y hashes](invoice_number_brazil_jpeg.json)

## Activación

El piloto brasileño se activa con `OPERIA_REVIEW_NUMBER_BRAZIL=1`. Esa activación incluye la confirmación JPEG. Para comparar contra el comportamiento anterior del piloto, iniciar el worker con `OPERIA_REVIEW_NUMBER_BRAZIL_JPEG=0`.

Mantener el piloto optativo y validar con ejemplos públicos brasileños de generadores y jurisdicciones distintos. La prueba siguiente debe incluir PDF, JPEG comprimido y capturas incompletas, y medir por separado la cobertura y las sugerencias incorrectas antes de ampliar la activación. Los dos JPEG que siguieron vacíos en el lote reservado eran del perfil más degradado.
