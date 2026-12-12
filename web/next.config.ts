import type { NextConfig } from 'next';

const ocrFiles = [
  './node_modules/@hyzyla/pdfium/dist/*.wasm',
  './node_modules/@tesseract.js-data/eng/4.0.0_best_int/*',
  './node_modules/tesseract.js/src/**/*',
  './node_modules/tesseract.js-core/**/*',
];
const config: NextConfig = {
  poweredByHeader: false, output: 'standalone',
  serverExternalPackages:['@hyzyla/pdfium','tesseract.js','tesseract.js-core','sharp'],
  outputFileTracingIncludes:{'/api/ready':ocrFiles, '/api/extract':ocrFiles, '/api/preview':ocrFiles},
};
export default config;
