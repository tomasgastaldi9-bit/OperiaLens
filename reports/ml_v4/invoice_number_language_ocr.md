# OCR del número de factura en español y portugués

Conviene conservar `eng` para el OCR de página. El cambio de idioma redujo las lecturas exactas de 56 a 53 sobre 80 y elevó las sugerencias incorrectas de 4 a 9. La relectura automática probada recuperó un acierto respecto del idioma local. El recorte con caja anotada leyó 3 de los 4 ejemplos públicos en ambos idiomas y mostró margen de mejora en la localización.

## Diseño y criterio

El protocolo se fijó en `14c93d8`. El lote incluye 64 facturas sintéticas de cuatro diseños ya reservados para la regla localizada. Cada una se evalúa como JPEG al 55 % con calidad 35 y como imagen con desenfoque gaussiano de radio 1,7. Son 128 capturas de 64 originales, con 80 números presentes y 48 campos que deben quedar vacíos. Los otros cuatro archivos son ejemplos públicos de Invopop y NFePHP, identificados por hash. [Lote anterior](invoice_number_localized.md) · [Manifiesto público](invoice_number_locale_public.json)

Se comparan tres configuraciones con el mismo preprocesado y las mismas reglas de extracción. El lote entrega el idioma del documento a la variante que cambia de modelo. Se mide el texto exacto en la caja del número con un IoU mínimo de 0,35.

- **Página en inglés.** Tesseract `eng` con los mismos parámetros del worker. Se comprobó que el texto y los tokens coinciden con la ruta normal del worker en los cuatro archivos públicos y dos capturas sintéticas.
- **Página localizada.** Tesseract `spa` o `por`, según el idioma conocido en el benchmark.
- **Página localizada con relectura automática.** Si el extractor se abstiene, se recorta la caja de la palabra a la derecha o debajo de una etiqueta local inequívoca. Se excluyen fechas, evidencias competidoras y cajas próximas al borde. Para emitir un número, dos lecturas deben coincidir en texto y caja, con Tesseract localizado en PSM 7 e inglés en PSM 8.
- **Recorte anotado, diagnóstico.** Se aplica PSM 7 a la caja anotada por el benchmark. Esta medida estima cuánto puede recuperar el OCR con una ubicación ya conocida. Sus lecturas quedan fuera de las métricas de extracción.

## Capturas sintéticas de estrés

| Métrica | Página en inglés | Página localizada | Localizada con recorte |
| --- | ---: | ---: | ---: |
| Lecturas exactas | 56/80 | 53/80 | 53/80 |
| Números extraídos con evidencia | 30/80 | 29/80 | 30/80 |
| Campos vacíos correctos | 46/48 | 43/48 | 43/48 |
| Sugerencias incorrectas | 4 | 9 | 9 |
| Decisiones correctas de la ruta inglesa perdidas | 0 | 16 | 16 |
| Casos que pasan de acierto o abstención a sugerencia errónea | 0 | 8 | 8 |

| Grupo | Lectura de página en inglés | Lectura de página localizada | Extracción en inglés | Extracción localizada |
| --- | ---: | ---: | ---: | ---: |
| Español | 29/40 | 31/40 | 14/40 | 13/40 |
| Portugués | 27/40 | 22/40 | 16/40 | 16/40 |
| JPEG al 55 % | 23/40 | 26/40 | 11/40 | 13/40 |
| Desenfoque | 33/40 | 27/40 | 19/40 | 16/40 |

La relectura se activó en 9 de 128 capturas y recuperó un número adicional respecto de la página localizada, sin errores adicionales en ese paso. Con caja anotada, el recorte leyó 76 de 80 números con `eng` y 67 de 80 con el idioma local. El p95 experimental de extracción fue de 294 ms en inglés, 295 ms con idioma local y 338 ms con relectura. El p95 del recorte en los nueve intentos fue de 216 ms. Los tiempos incluyen preprocesado, OCR y extracción, y excluyen el arranque del worker, I/O de red y la lectura con caja anotada. La medición usó dos procesos y parte de la ejecución coincidió con la suite de serving.

## Ejemplos públicos

| Ejemplo | Lectura de página en inglés / localizada | Extracción con recorte automático | Lectura con caja anotada (inglés / localizada) |
| --- | --- | --- | --- |
| TicketBAI | Sí / Sí | Campo vacío | Sí / Sí |
| VERI*FACTU | No / No | Campo vacío | No / No |
| DANFE | No / No | Campo vacío | Sí / Sí |
| DANFSe | No / No | Campo vacío | Sí / Sí |

Las tres configuraciones dejaron el campo vacío en los cuatro ejemplos públicos. El recorte automático no encontró una región elegible en esos documentos. El recorte anotado recuperó ambos números brasileños que faltaban en el OCR de página. El identificador largo de VERI*FACTU siguió sin una lectura exacta.

## Reproducir

Python 3.12.14, Pillow 13.0.0, Tesseract 5.5.0 y DejaVu Sans y Serif. Los paquetes `spa` y `por` son de `tessdata_fast` y se descargan en una carpeta de trabajo. El paquete `eng` es el del worker de Debian. El benchmark verifica los SHA-256 de los tres modelos y de los archivos públicos. [Preparación de los cuatro ejemplos](invoice_number_locales.md#reproducir)

```sh
out="$PWD/private/ml-v4/language-ocr"
mkdir -p "$out/tessdata"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

cp /usr/share/tesseract-ocr/5/tessdata/eng.traineddata "$out/tessdata/"
revision=87416418657359cb625c412a48b6e1d6d41c29bd
for lang in spa por; do
  curl --fail --location "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/$revision/$lang.traineddata" \
    --output "$out/tessdata/$lang.traineddata"
done

uv run --locked --no-group research python -m operia.number_language_ocr_benchmark \
  --jobs 2 --tessdata "$out/tessdata" --public-root private/ml-v4/number-locales/public \
  --output "$out/results.json"

OPERIA_VERIFY_LEAN=1 uv run --isolated --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py tests/test_number_pilot_gate.py \
  tests/test_number_role_evidence.py tests/test_number_header_review.py tests/test_number_label_review.py
```

Pasaron 31 pruebas de inferencia y serving. [Métricas y hashes por captura](invoice_number_language_ocr.json)

## Prioridad siguiente

Probar un localizador de la región del número para DANFE y DANFSe que funcione cuando el OCR inicial todavía no leyó el valor. Evaluarlo con diseños brasileños reservados, controles de clave de acceso y recortes incompletos, usando `eng` como referencia. Exigir aciertos nuevos con evidencia espacial y cero sugerencias incorrectas nuevas antes de integrarlo.
