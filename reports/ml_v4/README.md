# Operia Lens ML V4

El objetivo es medir si el OCR localizado y la selección aprendida de candidatos mejoran la extracción de número, subtotal, impuestos y total. Se usa el modelo servido como comparador fijo y se mide cada campo con su evidencia.

## Etapas

1. Releer números de factura sobre regiones propuestas por el OCR de página. Medir candidatos recuperados, cambios incorrectos y casos sin una región utilizable.
2. Extender la lectura localizada a importes. Verificar la asociación entre etiquetas, columnas y valores. Incluir casos con columnas intercambiadas y ajustes.
3. Generar candidatos de página y recorte con procedencia, caja, confianza y etiqueta de evaluación. Evaluar PaddleOCR si el entorno permite reproducirlo. Las referencias se usan para etiquetar y puntuar, y la generación trabaja sobre la entrada que tendría en producción.
4. Comparar regresión logística, XGBoost y un modelo de ranking contra el sistema actual y una regla de acuerdo. Fijar los hiperparámetros antes de abrir la prueba reservada.
5. Dividir calibración por plantilla para ajustar la probabilidad de acierto en una mitad y fijar la política de abstención en la otra. Un umbral requiere un mínimo de ocho sugerencias con evidencia y 90 % de precisión observada por campo en la mitad destinada a umbrales. Medir el efecto sobre cobertura y errores.
6. Comparar las variantes congeladas en la prueba reservada. Publicar precisión, recall, evidencia, errores nuevos, aciertos perdidos y latencia. Informar calibración y decidir qué cambios tienen evidencia suficiente para una prueba de integración.

## Datos y particiones

FATURA2 contiene facturas sintéticas de un generador externo. El estudio anterior de números incluyó 48 casos con una propuesta disponible. Su resultado motiva la prueba nueva, cuyo denominador incluye documentos con y sin propuestas. La procedencia, licencia y revisión del espejo se describen en [el informe anterior](../fatura2/README.md).

El manifiesto excluye las 23 plantillas de FATURA2 usadas en los experimentos anteriores. Las otras 27 se agrupan por plantilla antes de ejecutar OCR o entrenar. El orden se fija por SHA-256 del nombre de plantilla y se seleccionan 16 documentos por plantilla por el mismo criterio aplicado al nombre de archivo. El conjunto contiene 160 documentos de entrenamiento, 128 de calibración y 144 de prueba. El comando verifica el hash de cada Parquet y la unicidad por nombre y bytes de imagen entre las particiones. [Manifiesto congelado](fatura2_cohorts.json)

Para importes se usa el generador V3 con tres originales nuevos por familia y dos perfiles por original (limpio y JPEG). Se añaden tablas con seis originales por cada orden de columnas. Dos órdenes se asignan a cada partición y se alternan documentos sin ajuste, con descuento y con retención. Los identificadores, familias y órdenes están fijados en el código. FATURA2 se usa para número y las filas sin anotación se excluyen del ajuste y de las métricas. Los resultados sintéticos se interpretarán dentro de esos dominios. La medición en facturas reales queda como una etapa posterior.

```sh
uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.ml_v4_cohorts
```

## Prueba reservada y decisión

Se entrenaron las tres variantes con 280 páginas. Las 176 páginas de calibración se dividieron por plantilla en dos grupos de 88 páginas. Se fijaron el artefacto y los umbrales antes de abrir la prueba. El código de extracción forma los recortes desde cajas obtenidas por el OCR y las reglas. Lee nuevamente hasta dos cajas por campo, con Tesseract en modo de una línea. En tablas exige tres encabezados distintos y alinea los importes de la siguiente fila con sus columnas. La correspondencia no depende de que la suma cierre. [Sello de desarrollo](development_seal.json) · [Modelos y calibradores](models.joblib)

La prueba contiene 192 páginas de 17 plantillas o familias. FATURA2 aporta 144 páginas con 128 números anotados. El generador V3 y las tablas aportan 48 páginas. Las políticas solo completan campos cuando el extractor vigente se abstiene. Las tablas siguientes cuentan aciertos con evidencia.

| Número de factura | Aciertos de 176 referencias | Valores incorrectos nuevos | Valores devueltos | Precisión de evidencia |
| --- | ---: | ---: | ---: | ---: |
| Extractor vigente | 17 | 0 | 17 | 100 % |
| Acuerdo entre página y recorte | 45 | 1 | 46 | 97,8 % |
| Regresión logística calibrada | 68 | 5 | 73 | 93,2 % |
| XGBoost calibrado | 75 | 9 | 84 | 89,3 % |
| Ranking por pares calibrado | 74 | 17 | 91 | 81,3 % |

En FATURA2, la segunda lectura aumentó el número de referencias con al menos un candidato correcto y localizado de 24 a 49 sobre 128. La regresión logística devolvió 39 números correctos y tres incorrectos. En los 36 documentos V3, las tres variantes aprendidas conservaron los 17 aciertos base y agregaron errores sin recuperar números adicionales. Las tablas aportaron 12 aciertos nuevos para cada modelo. Los resultados por fuente importan para la decisión de integración.

| Importes combinados | Aciertos de 136 referencias | Valores incorrectos | Aciertos perdidos |
| --- | ---: | ---: | ---: |
| Extractor vigente | 50 | 5 | 0 |
| Acuerdo entre página y recorte | 83 | 5 | 0 |
| Políticas aprendidas con umbrales calibrados | 50 | 5 | 0 |

Los importes no alcanzaron el criterio de soporte y precisión en el grupo de umbrales, por lo que las políticas aprendidas se abstuvieron en campos adicionales. Los 33 aciertos nuevos de la regla de acuerdo se concentraron en las 12 tablas de prueba. Los cinco valores incorrectos ya estaban en el extractor de referencia y se conservaron por diseño. Esta concentración limita la evidencia para activar la regla en otros formatos.

El Brier sobre las sugerencias antes del umbral fue 0,0526 para regresión logística, 0,0528 para XGBoost y 0,0530 para el ranking por pares. El archivo de métricas incluye frecuencia observada y probabilidad media en cinco intervalos, por fuente. La regresión logística mantuvo el umbral de precisión observado en la prueba conjunta para número. XGBoost recuperó siete números más y agregó cuatro errores adicionales. El ranking por pares superó la cobertura de ambos y tuvo más errores.

En documentos donde se ejecutó OCR localizado, la mediana de la etapa de recortes fue de 187 ms en FATURA2 (42 páginas) y 625 ms en los documentos propios (35 páginas). Los valores dependen de la concurrencia del benchmark. La evaluación registra también la latencia del extractor base y el coste promedio de puntuar y calibrar. [Métricas de prueba](evaluation.json)

**Decisión.** Conservar ML V4 como artefacto experimental. La regresión logística ofrece el mejor equilibrio de las tres variantes en esta prueba para número. Para importes, ampliar la evidencia de la regla de acuerdo en plantillas variadas antes de activar sugerencias. El piloto técnico de ML queda completo sobre facturas sintéticas y la precisión en facturas reales sigue pendiente.

## Reproducir los modelos y las métricas

Ejecutar desde la raíz con Tesseract 5.5.0, el lock de Python, DuckDB 1.4.3 y XGBoost CPU 3.4.1. La regresión y los árboles usan semilla 42. Los JSON de candidatos se guardan localmente. Sus hashes de contenido en el sello identifican la ejecución publicada, que incluye tiempos de CPU variables.

```sh
export OMP_THREAD_LIMIT=1
run_dir=private/ml-v4
for split in train calibration test; do
  uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.ml_v4_data \
    --split "$split" --output "$run_dir/fatura-$split.json.gz"
  uv run --locked --no-group research python -m operia.ml_v4_data \
    --source synthetic --split "$split" --output "$run_dir/synthetic-$split.json.gz"
done
uv run --locked --no-group research --with 'xgboost-cpu==3.4.1' python -m operia.ml_v4_models \
  --artifact "$run_dir/models.joblib" --train "$run_dir/fatura-train.json.gz" "$run_dir/synthetic-train.json.gz" \
  --calibration "$run_dir/fatura-calibration.json.gz" "$run_dir/synthetic-calibration.json.gz"
uv run --locked --no-group research --with 'xgboost-cpu==3.4.1' python -m operia.ml_v4_models \
  --artifact "$run_dir/models.joblib" --train "$run_dir/fatura-train.json.gz" "$run_dir/synthetic-train.json.gz" \
  --calibration "$run_dir/fatura-calibration.json.gz" "$run_dir/synthetic-calibration.json.gz" \
  --test "$run_dir/fatura-test.json.gz" "$run_dir/synthetic-test.json.gz"
```

## Comparación con PaddleOCR

Se ejecutó PaddleOCR 3.8.0 en los primeros dos documentos de cada plantilla de la prueba FATURA2, según el orden fijado en el manifiesto. En las 18 páginas había 16 números anotados. El OCR de página de Tesseract alcanzó cuatro, Tesseract con recortes siete y PaddleOCR cinco. Las dos fuentes juntas ofrecieron diez números correctos con evidencia. La mediana de OCR con Paddle fue de 3,98 s por página en este entorno. Esta comparación mide candidatos alcanzables. Los modelos V4 evaluados se entrenaron con Tesseract de página y recortes. [Comparación y lista de documentos](paddle.json)

```sh
uv sync --project runtimes/paddle --locked
uv run --locked --no-group research python -m operia.recovery_experiment --preflight
uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.ml_v4_paddle \
  --primary private/ml-v4/fatura-test.json.gz --output private/ml-v4/paddle.json
OMP_THREAD_LIMIT=1 uv run --locked --no-group research --with 'xgboost-cpu==3.4.1' pytest -q \
  tests/test_ml_v4_candidates.py tests/test_ml_v4_models.py tests/test_date_reread.py tests/test_external_header_benchmark.py
```

Pasaron 18 pruebas. Se reprodujeron las métricas reservadas desde el modelo publicado, con excepción de los tiempos de ejecución.
