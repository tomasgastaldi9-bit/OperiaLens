# Roadmap del piloto de recuperación del número de factura

**Resultado objetivo.** Entregar un flujo optativo que, al reconocer una etiqueta de número en una imagen y dejar el valor vacío, pueda sugerir un número con evidencia verificable. El revisor podrá corregirlo o descartarlo antes de exportar. El piloto quedará listo para evaluar con datos sintéticos y con una decisión de ampliación respaldada por métricas.

**Punto de partida.** En LedgerLens, la segunda lectura experimental recuperó 57 números correctos en 160 capturas, con cero confirmaciones incorrectas. La interfaz ya orienta al revisor ante la etiqueta encontrada o el posible recorte. La recuperación requiere verificar la ruta completa del worker y su transferencia a otro generador. [Evidencia anterior](number_label_review.md)

| Hito | Trabajo | Evidencia de cierre |
| --- | --- | --- |
| 1. Integración optativa | Ejecutar la segunda lectura después del extractor y del acuerdo de página, ante abstención con etiqueta fiable en imágenes. Corroborar la palabra en el recorte y aplicar las protecciones de borde. | Prueba del worker con OCR real. Preservación del campo previo, valor editable y caja de evidencia. |
| 2. Validación reproducible | Congelar la política. Comparar extracción y recuperación en un lote nuevo de LedgerLens y otro generador, con capturas completas y recortes. Diagnosticar los fallos y usar datos de desarrollo antes de repetir una prueba reservada. | Métricas por fuente y tipo de captura, incluidas abstenciones, nuevas sugerencias incorrectas, cambios de resultados previos y tiempo total del worker. |
| 3. Flujo completo de revisión | Verificar vista de evidencia, edición, restablecimiento de la verificación, sustitución de documentos y exportación original y revisada. | Pruebas de navegador con OCR servido y exportación firmada. |
| 4. Piloto sintético | Preparar casos reproducibles con y sin sugerencia correcta, recortes y valores cerca del borde. Definir un ejercicio corto que compare correcciones y tiempo de revisión. | Paquete local de casos, referencias, plantilla de medición y decisión sobre ampliación. |

## Criterios para ampliar

- Recuperar al menos ocho números correctos con evidencia por cada 40 documentos de la cohorte objetivo.
- Obtener cero sugerencias incorrectas nuevas en cada lote reservado. Conservar las respuestas previas y mantener la abstención ante evidencia de recorte del número.
- Completar las solicitudes dentro de los 25 s del worker y registrar p95, fallos y tiempos con y sin recuperación.
- Exigir verificación humana antes de exportar. Mantener distinguibles la sugerencia original y la corrección.

El alcance usa facturas públicas sintéticas y casos generados por Operia. La revisión humana se mide cuando haya un revisor disponible. El paquete, los resultados técnicos y la decisión del piloto se entregan con independencia de esa disponibilidad. Si una condición de calidad falla, el trabajo sigue bajo este goal hasta diagnosticarla y documentar una decisión respaldada por pruebas. La activación por defecto queda condicionada a evidencia suficiente.
