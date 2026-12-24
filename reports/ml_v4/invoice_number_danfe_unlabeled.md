# DANFE con número principal sin «Nº»

El piloto recuperó los 5 PDF reservados de ERP Brasil. Las 10 conversiones JPEG quedaron sin número. Los 5 recortes se mantuvieron vacíos. La regla se incorpora al piloto optativo.

La regla anterior para bloques verticales requería «Nº» en la misma línea del número. La nueva ruta busca un candidato con tres grupos de tres dígitos debajo de «DANFE», con «Série» en la línea inferior y la etiqueta de clave de acceso en una columna a la derecha. Se exige que la caja esté alineada con el título y «Série» y que no haya otro candidato admisible. El recorte conserva la relectura y los límites del piloto. [Localizador](../../operia/number_brazil_locator.py)

El OCR da palabras y cajas. La asociación decide qué palabra pertenece al campo. Un patrón de nueve dígitos por sí solo puede coincidir con el recibo o con otro identificador. La geometría reduce esa ambigüedad a cambio de perder cobertura cuando el OCR fragmenta el número, omite un rótulo o la captura corta parte del encabezado.

## Medición reservada y regresiones

La regla y el manifiesto se fijaron en `0187b90` antes de evaluar cinco XML públicos adicionales de ERP Brasil. Se conservó la primera página de cada PDF generado. Esta tanda usa números distintos del lote de desarrollo de PE, SP y PR. Los cinco casos reservados son de SP y comparten un generador. Cada caso tiene una captura de PDF, dos reducciones JPEG y un recorte sin número completo que conserva la clave. [Manifiesto reservado](invoice_number_danfe_unlabeled_manifest.json)

Se compararon tres configuraciones por HTTP con dos workers, usando el valor exacto con sus ceros a la izquierda y una superposición IoU mínima de 0,35 con la caja principal. Se incluyeron el lote de diagnóstico de ERP Brasil y la regresión externa de DANFE y DANFSe. [Resultados por captura](invoice_number_danfe_unlabeled.json)

| Lote | PDF correctos | JPEG correctos | Recortes en blanco |
| --- | ---: | ---: | ---: |
| ERP Brasil de desarrollo | 3/3 | 0/6 | 3/3 |
| ERP Brasil reservado | 5/5 | 0/10 | 5/5 |
| Regresión de otros diseños | 6/8 | 6/16 | 8/8 |

En 192 solicitudes respondidas correctamente no hubo sugerencias incorrectas ni confusiones con claves de acceso o copias del recibo. Los 12 aciertos de los diseños anteriores coincidieron por documento y captura. El p95 del piloto fue de 3,03 s en el lote reservado y de 3,89 s en la regresión. Pasaron 39 pruebas de inferencia y serving. La prueba unitaria nueva cubre el recibo duplicado, la ausencia de una relación espacial requerida y la ambigüedad de dos candidatos.

En el diagnóstico de los diez JPEG reservados, el OCR de página detectó indicios del formato en 4 y los dos modos del encabezado propusieron una región en 0. El resultado en PDF mide la asociación en un generador específico. El umbral para ampliar la activación incluye también las capturas JPEG.

## Reproducir

Usar la revisión de ERP Brasil y el entorno de renderización del [informe anterior](invoice_number_danfe_vertical.md#reproducir). Para generar el lote nuevo, ejecutar desde la raíz del repositorio después de clonar `erp` dentro de la carpeta indicada.

```sh
out="$PWD/private/ml-v4/danfe-vertical"
(
  cd "$out/erp" &&
  uv run --python 3.10 --isolated --with . python - "$out" <<'PY'
import subprocess
import sys
from pathlib import Path
from erpbrasil.edoc.pdf.base import ImprimirXml

out = Path(sys.argv[1])
for index, source in enumerate(sorted(Path("tests/xml").glob("35*.xml"))[1:6], 1):
    pdf = out / f"reserved-{index}.pdf"
    ImprimirXml.imprimir(caminho_xml=str(source.resolve()), output_dir=str(pdf))
    subprocess.run(["pdfseparate", "-f", "1", "-l", "1", str(pdf), str(out / f"first-{index}-%d.pdf")], check=True)
PY
)
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.number_brazil_external_benchmark \
  --manifest reports/ml_v4/invoice_number_danfe_unlabeled_manifest.json \
  --root "$out" --output "$out/no-marker-unlabeled.json"
```

El benchmark verifica los hashes de los XML y del raster PDF antes de realizar las solicitudes. Para repetir la regresión previa, ejecutar el [benchmark externo](invoice_number_brazil_external.md#reproducir) sobre el manifiesto predeterminado.

Mantener el piloto optativo y medir un preprocesado localizado del bloque de encabezado de ERP Brasil sobre JPEG. Reservar nuevas capturas para comprobar que la etapa de localización mejore con la compresión y conserve los controles de clave, recibo y recorte.
