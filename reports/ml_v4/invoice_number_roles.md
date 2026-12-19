# Evitar confundir el número de factura con una fecha o una orden de compra

Al usar el extractor base sobre un caso sintético del piloto, la fecha de emisión apareció como número de factura. La reproducción añadió órdenes de compra cuyo identificador también podía ser elegido por el extractor. El cambio protege la ruta normal de Tesseract y las dos rutas de recuperación optativas.

La protección localiza valores junto a etiquetas OCR de fecha o de orden de compra. Exige coincidencia en el texto y superposición de la evidencia antes de rechazar un valor como número de factura. Un número de factura puede tener formato de fecha o coincidir con el texto de otra región. Si su caja pertenece a la evidencia del número de factura, se conserva. Si una selección se descarta, el campo vuelve a quedar vacío y el piloto puede recuperar un alternativo con su propia caja y corroboración. La ruta PDF nativa experimental conserva su política.

## Validación reservada por tipo de campo

La primera tanda de 64 facturas sirvió para diagnosticar un caso en que «P.O.» se leyó como «RO.». Se agregó esa variante cuando está junto a un número y se volvió a validar en 64 facturas nuevas generadas con los índices 8 a 15. La revisión `e9826ee` fijó la regla y la segunda tanda antes de ejecutarla. Se publican los hashes de las imágenes y las métricas agregadas.

| Métrica | Inicial, protección desactivada | Protección activada |
| --- | ---: | ---: |
| Decisiones correctas, incluidos campos que deben quedar vacíos | 35/64 | 63/64 |
| Confusiones con fecha de emisión o vencimiento | 21 | 0 |
| Confusiones con orden de compra | 6 | 0 |
| Decisiones correctas previas que se perdieron | — | 0 |
| Sugerencias incorrectas nuevas | — | 0 |

Ocho números correctos en columnas volvieron a proponerse con evidencia después de eliminar la fecha competidora. Los 16 controles con un valor idéntico en dos campos conservaron el número en la caja correcta. Quedó un error preexistente de otro tipo, la palabra «Reference» elegida como número cuando el campo estaba vacío.

## Reproducir

Usar Python 3.12 y Tesseract 5.5.0 con inglés y DejaVu Sans y Serif. El benchmark sintético se genera en memoria y no requiere datos externos. Finaliza con error si reaparecen confusiones objetivo, aparecen sugerencias incorrectas nuevas o se pierde un resultado correcto previo.

```sh
mkdir -p private/ml-v4/number-role
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_role_benchmark \
  --offset 8 --output private/ml-v4/number-role/reserved.json

OPERIA_VERIFY_LEAN=1 uv run --isolated --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py tests/test_number_pilot_gate.py \
  tests/test_number_role_evidence.py tests/test_number_header_review.py tests/test_number_label_review.py
```

Para repetir el control del piloto, usar los dos comandos `operia.number_pilot_benchmark --check` del [procedimiento anterior](invoice_number_pilot.md#reproducir-la-validaci%C3%B3n).

## Regresión del piloto

El control del worker repitió 320 solicitudes en LedgerLens y FATURA2. Las 61 recuperaciones se mantuvieron en los totales, con 38 en originales de LedgerLens, 20 en originales de FATURA2 y tres números completos en el perfil de recorte de FATURA2. No se emitieron sugerencias nuevas en zonas del número cortadas. Pasaron las compuertas de ambos generadores y el mayor p95 por perfil fue de 2,12 s. Pasaron 26 pruebas Python con dependencias de producción y nueve de navegador con el worker servido, incluida la exportación JSON y CSV. El build de producción completó. [Métricas, manifiestos y regresión](invoice_number_roles.json)
