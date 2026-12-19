# Evitar que el rótulo «Reference» se tome como número de factura

El caso residual del benchmark de fechas y órdenes de compra tenía el campo vacío. Tesseract ubicó «Reference» en otra columna y la regla del extractor lo seleccionó como número. En la tanda de desarrollo también apareció «Customer» cuando formaba parte de «Customer Reference». [Benchmark anterior](invoice_number_roles.md)

La protección compara el texto y la caja seleccionados con los rótulos «Reference» y «Customer Reference», con o sin dos puntos. Para reconocer «Customer» como parte del rótulo, las dos palabras deben estar juntas. «Reference» puede ser un identificador válido cuando aparece inmediatamente después de una etiqueta explícita como «Invoice number:». El criterio se aplica después de que el extractor propone un valor y también durante la recuperación OCR.

## Validación reservada

Se fijaron el código y el generador en el commit `9b9b5be` antes de ejecutar el lote de índices 8 a 15. Son 64 imágenes sintéticas nuevas que cubren ocho escenarios. La comparación alterna solo la protección de «Reference» y exige coincidencia del texto y de su caja para contar un número como correcto. El caso conocido se ejecuta aparte del lote reservado.

| Métrica | Protección desactivada | Protección activada |
| --- | ---: | ---: |
| Decisiones correctas, incluidos los campos que deben quedar vacíos | 52/64 | 64/64 |
| Confusiones con el rótulo de referencia | 12 | 0 |
| Identificadores válidos con letras | 32/32 | 32/32 |
| Decisiones correctas previas que se perdieron | — | 0 |
| Sugerencias incorrectas nuevas | — | 0 |
| Documentos con cambios en otros campos | — | 0 |

El caso original pasó de «Reference» a campo vacío. Los 64 hashes reservados se comprobaron contra los 64 de desarrollo. El lote mide variantes controladas de los rótulos en inglés. La tasa de error en documentos de clientes sigue sin medir.

## Regresión del piloto

Los dos pilotos completaron 320 solicitudes y conservaron las 61 recuperaciones del benchmark previo. LedgerLens mantuvo 38 en originales. FATURA2 mantuvo 20 en originales y 3 cuando el número estaba completo dentro del recorte. No se propusieron números nuevos en regiones cortadas y el p95 máximo del worker con recuperación fue de 3,36 s por perfil. Parte de la medición coincidió con otras suites en el mismo entorno. Compiló el build de producción y pasaron 9 pruebas de navegador, incluidas la revisión y la exportación JSON y CSV. Pasaron 29 pruebas de Python con la instalación de producción. [Métricas, manifiestos y regresión](invoice_number_reference.json)

## Reproducir

Python 3.12.14, Tesseract 5.5.0 con inglés y DejaVu Sans y Serif. Las imágenes sintéticas se generan sin datos externos. El benchmark falla si reaparece el error de referencia, se pierde algún acierto previo, aparece una sugerencia incorrecta nueva o cambia otro campo.

```sh
mkdir -p private/ml-v4/number-reference
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_reference_benchmark \
  --offset 8 --output private/ml-v4/number-reference/reserved.json

OPERIA_VERIFY_LEAN=1 uv run --isolated --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py tests/test_number_pilot_gate.py \
  tests/test_number_role_evidence.py tests/test_number_header_review.py tests/test_number_label_review.py
```

Para repetir los pilotos públicos, usar los cohortes de LedgerLens y FATURA2 y agregar `--check` a los dos comandos de `operia.number_pilot_benchmark`. [Procedimiento de los pilotos](invoice_number_pilot.md#reproducir-la-validaci%C3%B3n)
