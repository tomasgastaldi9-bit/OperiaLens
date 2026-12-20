# Validación externa del piloto DANFE y DANFSe

El piloto recuperó 5 de 24 capturas externas completas, todas DANFSe. Mantuvo el campo vacío en los ocho recortes y evitó confundir las claves de acceso con números de factura. La cobertura quedó por debajo del umbral fijado para ampliar la activación.

## Corpus

El commit `263bf1a` fijó el código, las fuentes y las referencias antes del OCR. Se eligieron ocho documentos de prueba o demostración públicos por tener una página y un número verificable en PDF y XML. Cuatro son DANFE y cuatro son DANFSe. BrazilFiscalReport aporta siete y el port de DANFSe Nacional de abriciof un PDF reproducido de su fixture ficticia. Los documentos muestran jurisdicciones de AM, BA, MG, PA, PR, RS y SP. El conjunto incluye un solo generador externo de DANFE y los DANFSe siguen la familia del estándar nacional. La muestra mide transferencia a estos diseños. [Manifiesto, revisiones y hashes](invoice_number_brazil_external_manifest.json)

Se evaluó cada PDF original mediante OCR de página, un JPEG rasterizado al 64 % con calidad 42, un JPEG al 53 % con calidad 32 y un recorte JPEG que conserva la clave de acceso y corta el número. En los DANFE el recorte excluye además la copia impresa en el recibo superior. Se anotaron el número del encabezado principal con sus ceros iniciales y la caja que lo contiene. Un acierto requiere coincidencia exacta y un IoU mínimo de 0,35, y un recorte correcto exige abstención. La coincidencia con la clave se evalúa por contención de al menos el 80 % de la caja de salida.

## Resultados por HTTP

Se compararon tres configuraciones del mismo worker con dos workers de OCR y hasta dos solicitudes simultáneas por ejecución. Se midió el tiempo entre el envío del documento y la recepción de la respuesta completa de `/v1/extract?route=ocr`. Los 96 intentos proceden de 32 variantes de ocho originales.

| Capturas | Piloto desactivado | Piloto | Piloto y confirmación JPEG |
| --- | ---: | ---: | ---: |
| PDF original | 0/8 | 2/8 | 2/8 |
| JPEG al 64 % | 0/8 | 2/8 | 3/8 |
| JPEG al 53 % | 0/8 | 0/8 | 0/8 |
| DANFE, todas las capturas completas | 0/12 | 0/12 | 0/12 |
| DANFSe, todas las capturas completas | 0/12 | 4/12 | 5/12 |
| Abstención correcta en recortes | 8/8 | 8/8 | 8/8 |

El p95 fue de 1,77 s con el piloto desactivado, 3,29 s con el piloto habitual y 3,36 s con la confirmación JPEG. La solicitud más lenta de la configuración candidata tardó 3,76 s. Las 96 solicitudes respondieron correctamente. Hubo cero propuestas incorrectas y coincidieron los demás campos. Pasaron 37 pruebas de inferencia y serving.

La compuerta de activación exige al menos un acierto nuevo y una cobertura de al menos el 50 % en cada formato, además de preservar decisiones anteriores, evitar errores y mantener el p95 por debajo de 5 s. DANFE falló las dos condiciones de cobertura y DANFSe quedó en 5 de 12.

El OCR de página leyó los cuatro números DANFE en sus cajas, incluidos los ceros iniciales. Sin embargo, el localizador no encontró la región en ninguno de esos PDF al revisar el encabezado ampliado en PSM 11 y PSM 6. En estos documentos la región principal usa «Nº» junto al valor y «Série» en la línea inferior. La regla vigente de DANFE busca «Número» y «Série» en una misma fila. En los cuatro DANFSe se pudo localizar una región en los PDF y se confirmaron dos números completos.

## Reproducir

Ejecutar desde la raíz con Python 3.12.14, Pillow 13.0.0, Tesseract 5.5.0 en inglés, Node.js 24.22.3 y npm 11.19.1. Para los documentos de BrazilFiscalReport se usan los PDF publicados en el repositorio. Para Manaus se genera el PDF con el CLI de la revisión indicada y el XML ficticio publicado. La generación se verificó dos veces por hash.

```sh
root="$PWD/private/ml-v4/brazil-external"
mkdir -p "$root/sources" "$root/rendered"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

git clone https://github.com/Engenere/BrazilFiscalReport.git "$root/sources/fiscalreport"
git -C "$root/sources/fiscalreport" checkout --detach 280fe4be5568138961852ae6756c3cc8d00a2d89
git clone https://github.com/abriciof/danfse.git "$root/sources/abricio"
git -C "$root/sources/abricio" checkout --detach b3baad2e29a9576470738898376133dc761c7d57
(
  cd "$root/sources/abricio" &&
  npm ci --ignore-scripts --no-audit --no-fund &&
  node bin/danfse.js test/fixtures/nfse_exemplo.xml "$root/rendered/abricio-manaus.pdf"
)

uv run --locked --no-group research python -m operia.number_brazil_external_benchmark \
  --root "$root" --output "$root/results.json"
```

Agregar `--check` para que la reproducción devuelva un error si la configuración candidata falla alguna compuerta de activación. La prueba comprueba los hashes del PDF y del XML antes de cada ejecución. Los repositorios enlazados son las fuentes de los archivos. Este informe publica métricas y anotaciones. [Resultados por captura](invoice_number_brazil_external.json)

## Prioridad siguiente

Agregar una asociación para el bloque vertical «Nº» y «Série» en DANFE, usando la caja del encabezado principal para separar su número del recibo superior. Usar este lote para diagnóstico y reservar PDF de otra procedencia para verificar aciertos con evidencia, claves y recortes antes de reconsiderar la activación por defecto.
