# Piloto humano de fecha de emisión

Se prepararon dos lotes de seis documentos. Cada lote incluye dos casos que previamente admitieron una sugerencia, dos casos difíciles y dos controles ambiguos. Las imágenes proceden del corpus sintético externo [FATURA2](README.md). Los controles son PDF sintéticos que muestran fecha de emisión ambigua y vencimiento. Los lotes contienen archivos diferentes. La selección permite probar el flujo y no representa la frecuencia de dificultades en producción. El ZIP local usa archivos con nombres codificados. La referencia se genera aparte y se usa después de recibir los CSV.

## Iniciar el piloto

Desde la raíz del repositorio, con Node, Python, uv y Tesseract con datos de inglés:

```sh
uv sync --locked --no-group research
uv run --locked --no-group research --with 'duckdb==1.4.3' python -m reports.fatura2.date_pilot
npm --prefix web ci
NEXT_PUBLIC_OPERIA_DATE_PILOT=1 npm --prefix web run build
bash reports/fatura2/start_date_pilot.sh off
```

Extraer el archivo `private/date-pilot/lotes-fecha.zip`. Abrir la dirección local y usar las credenciales que muestra el lanzador. Hacer el lote A con la función apagada. En cada documento:

1. Cargarlo y pulsar **Extract fields**. Revisar la fecha primero, inspeccionando el documento y la evidencia que aparezca. Si la fecha de emisión no se puede resolver, dejar el campo vacío.
2. Verificar la fecha. Luego revisar el resto de campos, confirmar el formulario y hacer **Export JSON**. La medición guarda el tiempo hasta verificar la fecha. El tiempo de revisar los otros seis campos queda fuera.
3. Tras exportar los seis casos, hacer **Download pilot CSV**. Mantener la pestaña abierta durante el lote porque los registros residen en memoria.

Detener la primera instancia, ejecutar `bash reports/fatura2/start_date_pilot.sh on` y repetir con el lote B. Usar la URL que imprime el lanzador para que el CSV identifique correctamente la configuración. Una segunda persona puede comenzar con la función activa y el lote A, y luego hacer el lote B con la función apagada. Cada persona revisa cada documento una vez.

## Medidas

El CSV guarda el identificador codificado, la configuración, el tiempo de extracción, el tiempo hasta verificar la fecha, la suma de ambos, si hubo sugerencia, si la fecha confirmada difiere del valor inicial y la fecha exportada. Registra solo exportaciones aceptadas y conserva una fila por documento. No contiene imágenes, credenciales ni los otros campos de la factura.

```sh
uv run --locked --no-group research python -m reports.fatura2.date_pilot \
  --score /ruta/operia-date-pilot-off.csv /ruta/operia-date-pilot-on.csv
```

El resumen muestra las medianas por configuración, cuántas fechas hubo que introducir o corregir y cuántas exportaciones difieren de la referencia. Comparar el tiempo total y el número de errores antes de decidir si ampliar el piloto. Las comprobaciones automatizadas no se incluyen en esta medición. El piloto de una persona proporciona una primera señal y un resultado sin errores en 12 casos no basta para establecer una tasa de error de producción.
