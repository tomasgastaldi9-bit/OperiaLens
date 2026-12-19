# Demostración reproducible del piloto de número de factura

El recorrido de `/review?numberEdgeReview=1` incluye tres imágenes sintéticas propias. Se cargan como cualquier documento, pasan por OCR real y pueden reemplazarse desde el panel de ejemplos. El panel consulta el estado del servicio y avisa cuando la segunda lectura está deshabilitada. El exportador conserva por separado la extracción y la corrección.

## Probar en la app

Preparar las credenciales locales según el [README](../../README.md#run-the-demo), iniciar Compose y abrir la ruta autenticada del piloto.

```sh
OPERIA_REVIEW_NUMBER_LABEL=1 OPERIA_REVIEW_NUMBER_HEADER=1 docker compose up --build --wait
```

| Ejemplo | Resultado esperado |
| --- | --- |
| Recoverable number | La segunda lectura propone `INV-09018` con evidencia. El campo sigue editable. |
| Cropped number | Falta el número. Aparece el aviso del borde y el campo queda vacío. |
| Complete number near the edge | Se conserva `INV-09020` y el aviso orienta su verificación. |

Para ejecutar el modo de control, iniciar con `OPERIA_REVIEW_NUMBER_HEADER=0`. Los ejemplos quedan disponibles y la pantalla indica que usa la extracción estándar. El número recuperable queda vacío en ese modo. La verificación de campos antes de exportar es parte del producto. Los checks automatizados hacen esa verificación durante las pruebas.

Los PNG de demostración se generan con el renderizador sintético del proyecto y DejaVu Sans. El comando reproduce el contenido que se publica con la app.

```sh
uv run --locked --no-default-groups --group serving python -m operia.number_pilot_cases \
  --demo --output web/public/samples
```

## Validación automatizada

El check de CI usa los tres PNG entregados con la app, activa y desactiva la segunda lectura, llama a la API y verifica el valor recuperado y su caja, la abstención en el recorte y la preservación del valor previo. Las pruebas de navegador comprueban el reemplazo de ejemplos, el aviso de borde, la edición, el requisito de verificar y los dos formatos de exportación firmada.

```sh
OPERIA_VERIFY_LEAN=1 uv run --locked --no-default-groups --group serving --group serving-test \
  pytest -q tests/test_serving.py tests/test_real_invoice.py tests/test_number_pilot_gate.py

cd web
npm run lint
npm run build
PLAYWRIGHT_CHROMIUM_EXECUTABLE=/usr/bin/chromium npm run test:e2e
```

El benchmark ampliado usa los lotes congelados de [la validación del piloto](invoice_number_pilot.md#reproducir-la-validaci%C3%B3n). Ejecutar los dos comandos `operia.number_pilot_benchmark` de ese informe con `--check`. El programa escribe las métricas y termina con código distinto de cero si una fuente incumple alguno de estos criterios.

- Al menos ocho recuperaciones correctas en los 40 originales.
- Cero sugerencias incorrectas nuevas o nuevas propuestas en campos geométricamente cortados.
- Cero cambios a valores previos y a otros campos.
- Todas las solicitudes completadas dentro de 25 segundos.

El control corto de CI usa los archivos del repositorio. El benchmark ampliado requiere preparar los Parquet públicos fijados y sus manifiestos. Ambas verificaciones funcionan con datos sintéticos.

## Resultado de la repetición

| Cohorte | Sugerencias correctas nuevas | Sugerencias incorrectas nuevas | p95 con piloto |
| --- | ---: | ---: | ---: |
| LedgerLens original | 38/40 | 0 | 2,11 s |
| LedgerLens con encuadre recortado | 0/40 | 0 | 1,30 s |
| FATURA2 original | 20/40 | 0 | 0,70 s |
| FATURA2 con encuadre recortado | 3/40 | 0 | 0,55 s |

Las tres recuperaciones de FATURA2 con encuadre recortado corresponden a números que quedaron completos en la imagen. No hubo sugerencias nuevas en campos cortados ni modificaciones de respuestas previas u otros campos. Pasaron las 320 solicitudes y las compuertas de ambos generadores. Pasaron 17 pruebas en el entorno Python de producción y 13 pruebas del navegador. Dos pruebas del piloto de fecha quedaron omitidas por requerir sus fixtures locales. [Métricas](invoice_number_demo.json)

El piloto es optativo. En el recorrido automatizado, el control de exportación y la recuperación se verificaron de punta a punta. Los resultados cubren facturas sintéticas y el tiempo de servicio. En la preparación de los ejemplos se observó un caso sintético donde el extractor base tomó la fecha de emisión como número. La siguiente evaluación puede cubrir explícitamente fechas y órdenes de compra competidoras antes de ampliar la activación.
