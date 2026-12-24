# Localización del número DANFE en JPEG

El piloto localizó el encabezado en los 8 JPEG reservados de ERP Brasil y recuperó el número correcto en 6 por HTTP. La confirmación dejó en blanco dos JPEG de compresión fuerte, aunque la caja del número se había localizado. La ruta queda disponible en el piloto optativo.

El OCR de página habilita la búsqueda cuando encuentra indicios del formato. La ruta de rescate recorta la franja superior del documento, evita la zona habitual del recibo y amplía el recorte 3× con Lanczos. Tesseract lee el texto disperso del encabezado. El localizador proyecta cada caja a las coordenadas originales y exige el título DANFE, una única línea de nueve dígitos agrupados, «Série» debajo y el aviso de autenticidad con el dominio fiscal en la columna derecha. El dominio se usa como texto impreso. Dos relecturas del recorte original deben coincidir en valor y ubicación antes de completar el campo. La ruta solo se evalúa en JPEG verticales compatibles, con el número vacío, los indicadores del piloto habilitados y dentro de su presupuesto. [Localizador](../../operia/number_brazil_locator.py)

En desarrollo se compararon la escala de grises, el contraste y Otsu sobre la página, y un recorte ampliado que conservaba el requisito de leer «Chave de acesso». Esas cuatro variantes localizaron 0/6 encabezados. El recorte ampliado con el aviso y el dominio localizó 6/6 y confirmó 4/6. La regla aprovecha texto fiscal legible y su posición para reducir la ambigüedad. Depende de elementos que pueden quedar fuera de una foto o aparecer en otra posición en diseños con distinta diagramación.

## Medición reservada y regresiones

El código y el manifiesto quedaron fijados en `41f481d` antes de medir cuatro XML públicos adicionales de ERP Brasil. Todos son de SP y se renderizaron con el mismo generador. Se usaron el PDF, dos perfiles JPEG derivados y un recorte sin número completo por XML. La métrica HTTP exige el valor íntegro, incluidos los ceros iniciales, y una IoU de al menos 0,35 con la caja anotada del número principal. Se compararon el extractor base, el piloto brasileño con la política JPEG apagada y el piloto completo. [Manifiesto reservado](invoice_number_danfe_header_manifest.json)

| Lote con el piloto completo | PDF correctos | JPEG 64 % correctos | JPEG 53 % correctos | Recortes vacíos | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ERP Brasil reservado | 4/4 | 4/4 | 2/4 | 4/4 | 3,40 s |
| ERP Brasil del estudio anterior | 5/5 | 5/5 | 1/5 | 5/5 | 2,93 s |
| Regresión DANFE y DANFSe | 6/8 | 6/8 | 0/8 | 8/8 | 3,90 s |

El piloto con JPEG apagado obtuvo 4/4 PDF y 0/8 JPEG en el lote reservado. Las cuatro variantes de localización comparadas con el nuevo recorte obtuvieron 0/8. En 204 solicitudes HTTP no hubo errores, sugerencias incorrectas ni confusiones con la clave de acceso o el recibo. Los 12 aciertos de los otros diseños se conservaron por documento y perfil. DANFSe siguió por debajo del umbral de cobertura del piloto con 5/12 capturas completas correctas. El lote ERP Brasil del estudio anterior pasó de 0/10 a 6/10 JPEG correctos y conservó los cinco PDF correctos. Pasaron 40 pruebas de inferencia y serving. La nueva prueba unitaria comprueba que la región se descarte cuando falte «Série», falte el dominio o el dominio quede fuera de la columna del aviso.

El banco de laboratorio mide localización y relectura sin pasar por los filtros del endpoint. Una caja correcta puede perderse por el filtro inicial del OCR, el presupuesto o el desacuerdo entre relecturas. Las variantes JPEG comparten documentos y no cuentan como diseños independientes. Las cifras describen la asociación y la lectura bajo degradaciones controladas de un generador. [Resultados por captura](invoice_number_danfe_header.json) · [Banco de localización](../../operia/number_brazil_header_benchmark.py)

## Reproducir

Para renderizar los PDF, usar la revisión de ERP Brasil y el entorno del [informe original](invoice_number_danfe_vertical.md#reproducir). El renderer de esta medición usó Python 3.10.22 y LibreOfficeDev 26.8 alpha, revisión `2c87e51eeaa2b413ff4ae097b2705eea1995d8e5`. El siguiente bloque se ejecuta desde la raíz del repositorio con ERP Brasil clonado dentro de la carpeta indicada.

```sh
out="$PWD/private/ml-v4/danfe-vertical"
mkdir -p "$out/header-reserved"
(
  cd "$out/erp" &&
  uv run --python 3.10 --isolated --with . python - "$out/header-reserved" <<'PY'
import subprocess
import sys
from pathlib import Path
from erpbrasil.edoc.pdf.base import ImprimirXml

out = Path(sys.argv[1])
for index, source in enumerate(sorted(Path("tests/xml").glob("35*.xml"))[6:], 1):
    pdf = out / f"source-{index}.pdf"
    ImprimirXml.imprimir(caminho_xml=str(source.resolve()), output_dir=str(pdf))
    subprocess.run(["pdfseparate", "-f", "1", "-l", "1", str(pdf), str(out / f"holdout-{index}-%d.pdf")], check=True)
PY
)
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked --no-group research python -m operia.number_brazil_external_benchmark \
  --manifest reports/ml_v4/invoice_number_danfe_header_manifest.json \
  --root "$out" --output "$out/header-http.json"
uv run --locked --no-group research python -m operia.number_brazil_header_benchmark \
  --manifest reports/ml_v4/invoice_number_danfe_header_manifest.json \
  --root "$out" --output "$out/header-localization.json"
uv run --locked --no-group research python -m operia.number_brazil_header_benchmark \
  --manifest reports/ml_v4/invoice_number_danfe_vertical_manifest.json \
  --root "$out" --output "$out/header-development.json"
uv run --locked --no-group research python -m operia.number_brazil_external_benchmark \
  --manifest reports/ml_v4/invoice_number_danfe_unlabeled_manifest.json \
  --root "$out" --output "$out/previous-http.json"
```

Para repetir la regresión de otros diseños, usar los datos y comandos del [benchmark externo](invoice_number_brazil_external.md#reproducir). El benchmark HTTP valida los hashes de los XML y de los rasterizados. El entorno de inferencia usó Python 3.12.14, Pillow 13.0.0 y Tesseract 5.5.0.

El siguiente paso es mejorar la relectura de los dos JPEG más degradados y medir la transferencia con DANFE de otro generador público. Mantener la coincidencia de lecturas y repetir los controles de clave, recibo y recorte en ambos diseños.
