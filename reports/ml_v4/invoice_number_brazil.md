# Localización del número en DANFE y DANFSe

El benchmark de OCR anterior leyó los dos números brasileños al recibir sus cajas anotadas. Este prototipo estima esas cajas a partir del encabezado y vuelve a leer el número. [Diagnóstico anterior](invoice_number_language_ocr.md)

En DANFE busca una celda entre «Número» y «Série». En DANFSe busca debajo de «Número da NFS-e», con una columna vecina a la derecha y un rótulo inferior que delimita el recorte. Las dos variantes exigen evidencia de «Chave de acesso» como contexto del encabezado. La clave, el número de la DPS y los rótulos duplicados sirven como controles de confusión. La confirmación usa dos modos de Tesseract y exige acuerdo del texto y de su caja. Se preservan los ceros iniciales y en DANFE se aceptan puntos que separan grupos de tres dígitos.

## Resultados

La regla se fijó en `8e3c0e3` y los archivos sintéticos corregidos se fijaron en `4091a50` antes de medirlos. Se midieron 48 capturas de seis diseños sintéticos reservados, con 24 números completos y 24 casos de abstención, incluidos 12 recortes parciales. Cada diseño incluye ejemplos originales, JPEG al 64 % con calidad 42, claves impresas en grupos, un campo vacío y rótulos competidores. Los hashes reservados se compararon con los 16 de desarrollo.

| Conjunto | OCR habitual | OCR habitual y localizador |
| --- | ---: | ---: |
| DANFE sintético | 0/12 | 9/12 |
| DANFSe sintético | 0/12 | 11/12 |
| Ejemplos públicos de desarrollo | 0/2 | 2/2 |

En el lote reservado hubo cero sugerencias incorrectas nuevas, cero confusiones con la clave y cero propuestas en los doce recortes truncados. Los cuatro números que quedaron sin recuperar correspondían al perfil JPEG. El p95 del paso adicional fue de 960 ms en el lote sintético. Pasaron 34 pruebas y el localizador se abstuvo en los 14 controles externos al formato brasileño.

El primer lote reservado recuperó 0 de 24 números. La inspección mostró que el generador superponía el rótulo de la clave con sus dígitos en algunos diseños y juntaba líneas del encabezado en otros. Se corrigieron las separaciones y se regeneraron los números y las claves con una versión nueva del generador. Los hashes de ambos lotes y el resultado inicial figuran en el JSON. La regla del localizador fue la misma en ambas mediciones.

Se recuperaron los números de los dos ejemplos públicos de NFePHP con evidencia en la caja anotada. Esos ejemplos se usaron durante el desarrollo y la medición de generalización se hizo con el lote sintético reservado. [Fuentes públicas y referencias](invoice_number_locale_public.json)

## Cómo se midió

Se ejecutó el OCR habitual y se probó el localizador únicamente en campos vacíos. Un acierto requiere el valor exacto y un IoU de al menos 0,35 con la caja del número. Se cuenta como confusión con clave si al menos el 80 % de la caja propuesta cae en la región anotada de la clave. Las compuertas exigen al menos tres aciertos nuevos por formato, aciertos en ambos ejemplos públicos de desarrollo, cero nuevas sugerencias incorrectas, cero propuestas en recortes truncados y conservación de los aciertos previos. [Métricas y hashes por documento](invoice_number_brazil.json)

La evaluación ejecuta el prototipo fuera del worker público. El siguiente paso es probar un piloto optativo en el worker con más diseños brasileños reservados y JPEG de baja calidad. El piloto debe medir el límite de latencia de la solicitud completa y conservar las compuertas de caja, recortes y claves antes de ampliar su uso.

## Reproducir

Python 3.12.14, Pillow 13.0.0, Tesseract 5.5.0 con inglés y DejaVu Sans y Serif. Los dos ejemplos públicos se toman del [manifiesto con revisión, hashes y referencia](invoice_number_locale_public.json). La sección de [preparación de datos](invoice_number_locales.md#reproducir) identifica los archivos de NFePHP.

```sh
out=private/ml-v4/brazil-number
mkdir -p "$out"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_brazil_benchmark \
  --split development --check \
  --public-root private/ml-v4/number-locales/public --output "$out/development.json"

uv run --locked --no-group research python -m operia.number_brazil_benchmark \
  --split reserved --check \
  --public-root private/ml-v4/number-locales/public --output "$out/reserved.json"

OPERIA_VERIFY_LEAN=1 uv run --isolated --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_number_brazil_locator.py tests/test_serving.py tests/test_real_invoice.py \
  tests/test_number_pilot_gate.py tests/test_number_role_evidence.py tests/test_number_header_review.py   tests/test_number_label_review.py
```
