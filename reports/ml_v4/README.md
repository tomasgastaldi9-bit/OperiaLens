# Operia Lens ML V4

El objetivo es medir si el OCR localizado y la selección aprendida de candidatos mejoran la extracción de número, subtotal, impuestos y total. Se usa el modelo servido como comparador fijo y se mide cada campo con su evidencia.

## Etapas

1. Releer números de factura sobre regiones propuestas por el OCR de página. Medir candidatos recuperados, cambios incorrectos y casos sin una región utilizable.
2. Extender la lectura localizada a importes. Verificar la asociación entre etiquetas, columnas y valores. Incluir casos con columnas intercambiadas y ajustes.
3. Generar candidatos de página y recorte con procedencia, caja, confianza y etiqueta de evaluación. Evaluar PaddleOCR si el entorno permite reproducirlo. Las referencias se usan para etiquetar y puntuar, y la generación trabaja sobre la entrada que tendría en producción.
4. Comparar regresión logística, XGBoost y un modelo de ranking contra el sistema actual y una regla de acuerdo. Seleccionar la configuración con validación agrupada por plantilla dentro de entrenamiento.
5. Calibrar la probabilidad de acierto en la partición correspondiente y fijar allí la política de abstención por campo. Medir el efecto sobre cobertura y errores.
6. Comparar las variantes congeladas en la prueba reservada. Publicar precisión, recall, evidencia, errores nuevos, aciertos perdidos y latencia. Informar calibración y decidir qué cambios tienen evidencia suficiente para una prueba de integración.

## Datos y particiones

FATURA2 contiene facturas sintéticas de un generador externo. El estudio anterior de números incluyó 48 casos con una propuesta disponible. Su resultado motiva la prueba nueva, cuyo denominador incluye documentos con y sin propuestas. La procedencia, licencia y revisión del espejo se describen en [el informe anterior](../fatura2/README.md).

El manifiesto excluye las 23 plantillas de FATURA2 usadas en los experimentos anteriores. Las otras 27 se agrupan por plantilla antes de ejecutar OCR o entrenar. El orden se fija por SHA-256 del nombre de plantilla y se seleccionan 16 documentos por plantilla por el mismo criterio aplicado al nombre de archivo. El conjunto contiene 160 documentos de entrenamiento, 128 de calibración y 144 de prueba. El comando verifica el hash de cada Parquet y la unicidad por nombre y bytes de imagen entre las particiones. [Manifiesto congelado](fatura2_cohorts.json)

La evaluación de cada campo requiere anotaciones verificables. Para importes sin referencias adecuadas en FATURA2 se usará el generador propio, con familias y originales separados por partición. Los resultados sintéticos se interpretarán dentro de esos dominios. La medición en facturas reales queda como una etapa posterior.

```sh
uv run --locked --no-group research --with 'duckdb==1.4.3' python -m operia.ml_v4_cohorts
```
