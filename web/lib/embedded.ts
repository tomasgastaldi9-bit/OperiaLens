import 'server-only';
import { PDFiumLibrary } from '@hyzyla/pdfium';
import sharp from 'sharp';
import { createWorker, OEM, PSM } from 'tesseract.js';
import { extraction, FIELDS, valueSchemas, type Field, type Extraction } from './contract';

const version = 'tesseract-en-rules-v1';
const labels:Record<Field,RegExp> = {
  supplier:/^(?:supplier|vendor|seller|from)\b/i,
  invoice_number:/^invoice\s*(?:number|no\.?|#|id)/i,
  date:/^(?:invoice |issue )?date\b/i,
  currency:/^currency\b/i,
  subtotal:/^sub\s*total\b/i,
  tax:/^(?:sales tax|tax|vat)\b/i,
  total:/^(?:grand total|total due|amount due|balance due|total)\b/i,
};

async function raster(body:Buffer, pdf:boolean) {
  if (!pdf) {
    const image = sharp(body,{limitInputPixels:20_000_000,failOn:'error'});
    const meta = await image.metadata();
    if (!['png','jpeg','tiff'].includes(meta.format) || (meta.pages ?? 1) !== 1) throw new Error('Invalid image');
    return image.rotate().flatten({background:'white'}).resize(2400,2400,{fit:'inside',withoutEnlargement:true})
      .png().toBuffer({resolveWithObject:true});
  }
  const lib = await PDFiumLibrary.init();
  try {
    const doc = await lib.loadDocument(body);
    try {
      if (doc.getPageCount() !== 1) throw new Error('Expected a single page');
      const page = doc.getPage(0);
      const {originalWidth:w,originalHeight:h} = page.getOriginalSize();
      if (!(Math.min(w,h)>0 && Math.max(w,h)<=14400)) throw new Error('Invalid page size');
      const {data,width,height} = await page.render({scale:Math.min(2.5,2400/Math.max(w,h))});
      return await sharp(data,{raw:{width,height,channels:4}}).png().toBuffer({resolveWithObject:true});
    } finally { doc.destroy(); }
  } finally { lib.destroy(); }
}

function normalize(field:Field, text:string) {
  if (['subtotal','tax','total'].includes(field)) {
    const money = text.replace(/^(?:USD|EUR|[$€])\s*/i,'');
    if (!/^-?(?:\d+|\d{1,3}(?:,\d{3})+)\.\d{2}$/.test(money)) return null;
    return money.replaceAll(',','');
  }
  if (field === 'invoice_number' && !/^[a-z0-9./_-]+$/i.test(text)) return null;
  const parsed = valueSchemas[field].safeParse(text);
  return parsed.success ? parsed.data : null;
}

// Word boxes and preview are derived from the same oriented raster.
function fieldsFromTsv(tsv:string, width:number, height:number) {
  const lines = new Map<string,string[][]>();
  for (const line of tsv.split('\n')) {
    const row = line.split('\t');
    if (row[0] !== '5' || !row[11]?.trim()) continue;
    const id = row.slice(1,5).join(':');
    if (!lines.has(id)) lines.set(id,[]);
    lines.get(id)!.push(row);
  }
  const fields = {} as Extraction['fields'];
  for (const field of FIELDS) {
    const matches = [];
    for (const words of lines.values()) {
      const line = words.map(w=>w[11]).join(' ');
      const label = line.match(labels[field]);
      if (!label) continue;
      const raw = line.slice(label[0].length).replace(/^[\s:#]+/,'').trim();
      const value = normalize(field,raw);
      if (!value) continue;
      const part = words.slice(-raw.split(' ').length);
      const x = part.map(w=>Number(w[6]));
      const y = part.map(w=>Number(w[7]));
      const box = [
        Math.min(...x)*760/width, Math.min(...y)*510/height,
        Math.max(...part.map((w,i)=>x[i]+Number(w[8])))*760/width,
        Math.max(...part.map((w,i)=>y[i]+Number(w[9])))*510/height,
      ] as [number,number,number,number];
      matches.push({value,box});
    }
    const match = matches.length === 1 ? matches[0] : null;
    fields[field] = {
      engine:'tesseract',model_version:version,confidence:null,confidence_kind:null,
      decision_source:match?'rule':null, value:match?.value ?? null,evidence_box:match?.box ?? null,
      state:match?'review_required':'abstained',abstention_reason:match?null:'No unique labeled value',
    };
  }
  return fields;
}

export async function embedded(body:Buffer, operation:'preview'|'extract') {
  const pdf = body.subarray(0,5).toString() === '%PDF-';
  const image = await raster(body,pdf).catch(()=>null);
  if (!image) return null;
  if (operation === 'preview') return sharp(image.data).jpeg({quality:82}).toBuffer();
  const worker = await createWorker('eng',OEM.LSTM_ONLY,{
    langPath:process.cwd()+'/node_modules/@tesseract.js-data/eng/4.0.0_best_int',
    cacheMethod:'none', errorHandler:()=>{},
  });
  try {
    await worker.setParameters({tessedit_pageseg_mode:PSM.SINGLE_BLOCK,user_defined_dpi:'200'});
    const {data} = await worker.recognize(image.data,{}, {tsv:true});
    if (!data.tsv) throw new Error('No OCR output');
    return extraction.parse({
      request_id:crypto.randomUUID(),contract_version:1,document_kind:pdf?'pdf':'image',
      engine:'tesseract',model_version:version,review_required:true,
      coordinates:{origin:'top_left',width:760,height:510},
      fields:fieldsFromTsv(data.tsv,image.info.width,image.info.height),
    });
  } finally { await worker.terminate(); }
}
