# Número de factura en español y portugués

En 48 facturas sintéticas reservadas, el OCR leyó los 32 números presentes en la región correcta. El extractor se abstuvo en 30 de esos casos y propuso un valor de la región de fecha en los otros dos. Cuando el campo estaba vacío, se abstuvo correctamente 9 veces de 16 y propuso valores de la región de fecha en las 7 restantes.

## Resultados reservados

| Idioma | Documentos | Números leídos por OCR | Números extraídos con evidencia | Abstenciones correctas | Sugerencias de la región de fecha | Etiquetas de factura leídas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Español | 24 | 16/16 | 0/16 | 4/8 | 5 | 16/24 |
| Portugués | 24 | 16/16 | 0/16 | 5/8 | 4 | 4/24 |

La configuración normal y el piloto con relectura del encabezado dieron las mismas decisiones. En los 30 documentos donde se leyó el número y el extractor se abstuvo, había un candidato en la caja correcta sin respaldo de la regla de etiqueta o su geometría. En 12 de esos 30 casos, el OCR también leyó la etiqueta localizada. Esto identifica un problema de asociación incluso cuando la lectura de ambos textos funciona. El OCR de página usó `eng`, la configuración instalada en el worker. Las etiquetas se compararon tras normalizar acentos y puntuación.

### Ejemplos públicos

Se usaron dos facturas rectificativas renderizadas en español a partir de los ejemplos de Invopop y dos representaciones fiscales brasileñas de prueba de NFePHP. Las referencias se verificaron contra JSON, XML o la fila visible del documento. Para el DANFE se rasterizó el PDF antes de ejecutar OCR. [Fuentes, revisiones y regiones anotadas](invoice_number_locale_public.json)

| Ejemplo | Lectura exacta en la región | Extracción en el worker |
| --- | --- | --- |
| TicketBAI, rectificativa | Sí | Campo vacío |
| VERI*FACTU, rectificativa | Sin coincidencia exacta | Campo vacío |
| DANFE simplificado, homologación | Sin coincidencia exacta | Campo vacío |
| DANFSe v2, demostración | Sin coincidencia exacta | Campo vacío |

Los ejemplos públicos cubren formatos concretos y sirven como contraste con las plantillas sintéticas limpias. En tres de ellos el OCR de página no devolvió el identificador exacto como un solo token en la región anotada. En VERI*FACTU fragmentó el identificador largo. En el DANFE no detectó un token en esa caja y en el DANFSe leyó texto distinto. El ensayo mide la ruta rasterizada y su denominador excluye facturas de clientes.

## Protocolo

El commit `2c768a1` fijó el benchmark antes del OCR reservado. Se probaron dos diseños de desarrollo y cuatro diseños reservados. Para cada combinación de idioma y diseño se generaron cuatro números válidos y dos campos vacíos, con una fecha y una orden de compra visibles. Los 48 hashes reservados se compararon con los 24 de desarrollo. El lote público y sus regiones se fijaron en `8cba8a1` antes de ejecutar el extractor.

Un acierto exige el valor exacto y un IoU de al menos 0,35 con la caja anotada. En campos vacíos, solo cuenta que el extractor se abstenga. La atribución de un error a un campo vecino exige que al menos el 80 % de la caja de salida esté en su región. Ambas configuraciones pasan por el OCR de página normal y comparten esa lectura para aislar el efecto de la relectura piloto. [Resultados por documento y por diseño](invoice_number_locales.json)

## Reproducir

Desde la raíz del repositorio, usar Python 3.12.14, Pillow 13.0.0, Tesseract 5.5.0 con inglés y las fuentes DejaVu Sans y Serif. El render público se verificó con Chromium 156.0.8078.79 y Playwright 1.66.0 instalado en `web`. El comando del lote público verifica el SHA-256 de cada entrada. Pasaron 29 pruebas de inferencia y del worker en el entorno de producción.

```sh
locale_dir="$PWD/private/ml-v4/number-locales"
mkdir -p "$locale_dir/public"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

uv run --locked --no-group research python -m operia.number_locale_benchmark \
  --split development --output "$locale_dir/development.json"
uv run --locked --no-group research python -m operia.number_locale_benchmark \
  --split reserved --output "$locale_dir/reserved.json"

git clone https://github.com/invopop/gobl.html.git "$locale_dir/gobl"
git -C "$locale_dir/gobl" checkout --detach fa07f767fdd19c489693fb9621cb3d0e24383fc4
git clone https://github.com/nfephp-org/sped-da.git "$locale_dir/sped-da"
git -C "$locale_dir/sped-da" checkout --detach cfc671ac2a5e9c7082e467e5f3fb94836ded49ea

PW_TEST_SCREENSHOT_NO_FONTS_READY=1 node web/tests/render-locale-public.cjs \
  "$locale_dir/gobl" "$locale_dir/public"
cp "$locale_dir/sped-da/examples/nfe/test.pdf" "$locale_dir/public/danfe.pdf"
cp "$locale_dir/sped-da/docs/assets/danfse-v2-preview.png" "$locale_dir/public/danfse.png"

uv run --locked --no-group research python -m operia.number_locale_benchmark \
  --split reserved --public-manifest reports/ml_v4/invoice_number_locale_public.json \
  --public-root "$locale_dir/public" --output "$locale_dir/reserved-public.json"
```

## Prioridad siguiente

Agregar evidencia para etiquetas locales de factura y fecha, incluida su colocación en columnas. La primera prueba debe comparar aciertos con evidencia y falsas sugerencias de fecha en diseños nuevos, además de preservar los resultados del piloto en inglés. En los ejemplos públicos donde no aparece el número exacto en el OCR, medir aparte si los paquetes `spa` y `por` o una segunda lectura localizada amplían la cobertura.
