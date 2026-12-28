# Confirmación del tipo en encabezados DANFSe enderezados

Los JPEG inclinados de WeasyPrint pasaron de **12/20 a 16/20** números correctos y con evidencia válida en dos rondas sobre las mismas diez capturas. El p95 de todas las variantes WeasyPrint pasó de **3,94 s a 4,39 s**.

## Implementación

El piloto mantiene la ruta normal para un título DANFSe claro en el OCR de página. Si ese título queda dudoso, un JPEG inclinado que presenta «NFS-e» y un rótulo de servicios en una misma fila superior puede iniciar la verificación de tipo. El recorte compacto enderezado se lee en los mismos dos modos que ya utiliza el localizador. Una lectura que detecta un título DANFE en esta verificación interrumpe el intento. Para aceptar una casilla se exige la estructura DANFSe existente y la doble lectura del número. La búsqueda pasa al encabezado ancho solo cuando ambos modos del recorte compacto reconocen DANFSe y ninguno propone una casilla. Si se propone una casilla y falla la doble lectura, el piloto puede volver al raster original con el tiempo restante. [Localizador](../../operia/number_brazil_locator.py) · [Integración del piloto](../../operia/invoice_inference.py)

La evidencia se reproyecta al JPEG original y se somete a los controles de caja e identificadores competidores. Se conserva el plazo compartido entre la vista corregida y el retorno al raster original. Este diseño usa el OCR de localización como verificación de tipo y evita un escaneo adicional para clasificar. Una verificación fallida puede gastar parte del plazo y reducir el tiempo disponible para el retorno. [Pruebas de rótulos y verificación](../../tests/test_number_brazil_locator.py)

## Comparación por HTTP

Se compararon `a0afbe2` y `d2be0d2` con dos workers y las mismas capturas por revisión. El lote WeasyPrint se repitió dos veces con orden invertido en la segunda ronda. La regresión mixta, los DANFSe reservados anteriores y los ocho controles DANFE inclinados se ejecutaron una vez por revisión. Los controles añaden giros de −3° y +3° a los cuatro PDF DANFE de la regresión mixta. Se exige el número exacto y una IoU mínima de 0,35 con la caja original. [Datos por captura](invoice_number_danfse_type_verification.json)

| Lote | Solicitudes por revisión | p95 anterior | p95 nuevo | Números correctos |
| --- | ---: | ---: | ---: | ---: |
| WeasyPrint | 60 | 3,94 s | 4,39 s | 24 → 28 |
| Controles DANFE inclinados | 8 | 4,09 s | 4,00 s | 0 → 0 |
| Regresión mixta | 32 | 3,55 s | 3,76 s | 15 → 15 |
| DANFSe reservado anterior | 16 | 3,62 s | 3,49 s | 3 → 3 |

Por ronda, los JPEG inclinados pasaron de 6/10 a 8/10 y 6/10 a 8/10. El p95 de la revisión nueva fue de 4,39 s y 4,50 s por ronda. Hubo 2 solicitudes WeasyPrint por encima de 5 s entre las 60 de la revisión nueva. Se recuperaron 2 capturas distintas que antes quedaban vacías.

La primera versión (`4553508`) también recuperó 8 de 10 JPEG inclinados en ambas rondas, con un p95 de 5,84 s frente a 3,94 s. El seguimiento de las solicitudes más lentas mostró un escaneo ancho redundante después de fallar la doble lectura de una casilla propuesta en el recorte compacto. La regla final limita esa ampliación.

| Perfil WeasyPrint | Solicitudes por revisión | Correctos antes | Correctos después |
| --- | ---: | ---: | ---: |
| PDF | 10 | 10 | 10 |
| JPEG 64 % | 10 | 2 | 2 |
| JPEG 53 % | 10 | 0 | 0 |
| JPEG −3° | 10 | 6 | 8 |
| JPEG +3° | 10 | 6 | 8 |
| Recorte incompleto vacío | 10 | 10 | 10 |

Pasaron 59 pruebas. En 232 solicitudes se conservaron los aciertos previos y quedaron vacíos los recortes incompletos. Los demás campos coincidieron y no hubo errores HTTP ni confusiones con la clave fiscal o el recibo. No hubo sugerencias incorrectas. En los controles inclinados y ambos lotes de regresión coincidieron todos los números y las cajas.

Las dos rondas vuelven a usar las mismas capturas públicas; los resultados miden este conjunto y esta configuración de ejecución. La cobertura sobre documentos de clientes y la latencia con carga de producción siguen sin medirse.

El siguiente paso es diagnosticar los JPEG DANFSe sin inclinación al 53 %, que siguen sin recuperaciones en WeasyPrint. Separar fallas de lectura del rótulo, geometría de la casilla y confirmación de dígitos permite probar preprocesamiento solo en la etapa que falla. El criterio es recuperar números con evidencia original en dos fuentes públicas, conservar las abstenciones y sostener un p95 por lote de hasta 5 s.

## Reproducir

Preparar las fuentes de [WeasyPrint](invoice_number_danfse_wide_transfer.md#reproducir), [regresión mixta](invoice_number_brazil_external.md#reproducir) y [DANFSe reservado](invoice_number_danfse_latency.md#reproducir). La medición usó Python 3.12.14, Tesseract 5.5.0, OpenCV 5.1.0, Pillow 13.0.0 y dos CPU en cgroups.

```sh
root="$PWD/private/ml-v4"
out="$root/danfse-type"
mkdir -p "$out/prior"
git archive a0afbe2 | tar -x -C "$out/prior"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
  --root "$root" --before "$out/prior" --groups service_transfer --rounds 2 \
  --output "$out/service_transfer.json"
for group in goods_tilt regression service_holdout; do
  uv run --locked --no-group research python -m operia.number_brazil_latency_benchmark \
    --root "$root" --before "$out/prior" --groups "$group" --rounds 1 --output "$out/$group.json"
done
OPERIA_VERIFY_LEAN=1 uv run --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py tests/test_number_pilot_gate.py \
  tests/test_number_role_evidence.py tests/test_number_brazil_locator.py tests/test_session41.py \
  tests/test_external_header_benchmark.py
```
