import { z } from 'zod';

export const UPLOAD_MIB = process.env.NEXT_PUBLIC_UPLOAD_MIB === '4' ? 4 : 15;
export const LIMIT = UPLOAD_MIB * 1024 * 1024;
export const FIELDS = ['supplier', 'invoice_number', 'date', 'currency', 'subtotal', 'tax', 'total'] as const;
export type Field = typeof FIELDS[number];
export const LABELS: Record<Field, string> = {
  supplier: 'Supplier', invoice_number: 'Invoice number', date: 'Invoice date', currency: 'Currency',
  subtotal: 'Subtotal', tax: 'Tax', total: 'Total',
};
export const FORMATS = ['application/pdf', 'image/png', 'image/jpeg', 'image/tiff', 'application/octet-stream'];
export function fileMime(filename: string) {
  const extension = filename.toLowerCase().split('.').at(-1);
  if (extension === 'pdf') return 'application/pdf';
  if (extension === 'png') return 'image/png';
  if (extension === 'jpg' || extension === 'jpeg') return 'image/jpeg';
  if (extension === 'tif' || extension === 'tiff') return 'image/tiff';
  return null;
}

export const valueSchemas = {
  supplier: z.string().trim().min(1).max(1024),
  invoice_number: z.string().trim().min(1).max(256),
  date: z.iso.date(),
  currency: z.enum(['USD', 'EUR']),
  subtotal: z.string().regex(/^-?\d{1,30}\.\d{2}$/),
  tax: z.string().regex(/^-?\d{1,30}\.\d{2}$/),
  total: z.string().regex(/^-?\d{1,30}\.\d{2}$/),
};
const box = z.tuple([z.number(), z.number(), z.number(), z.number()]).refine(
  ([x, y, x2, y2]) => x >= 0 && y >= 0 && x2 > x && y2 > y && x2 <= 760 && y2 <= 510,
);
const prediction = z.object({
  value: z.string().nullable(), evidence_box: box.nullable(), state: z.enum(['review_required', 'abstained']),
  abstention_reason: z.string().nullable(), engine: z.literal('tesseract'), model_version: z.string(),
  confidence: z.number().min(0).max(1).nullable(), confidence_kind: z.literal('uncalibrated_model_score').nullable(),
  decision_source: z.enum(['rule', 'model']).nullable(),
});
export const extraction = z.object({
  request_id: z.string().min(1), contract_version: z.literal(1), document_kind: z.enum(['image', 'pdf']),
  coordinates: z.object({origin: z.literal('top_left'), width: z.literal(760), height: z.literal(510)}),
  engine: z.literal('tesseract'), model_version: z.string(), review_required: z.literal(true),
  fields: z.record(z.enum(FIELDS), prediction),
});
export type Extraction = z.infer<typeof extraction>;
export const review = z.object({value: z.string().nullable(), verified: z.literal(true)});
export const exportRequest = z.object({
  original: extraction, signature: z.string().regex(/^[a-f0-9]{64}$/),
  reviewed: z.record(z.enum(FIELDS), review), confirmed: z.literal(true), format: z.enum(['json', 'csv']),
}).superRefine((data, context) => {
  for (const field of FIELDS) {
    if (!valueSchemas[field].nullable().safeParse(data.reviewed[field].value).success) {
      context.addIssue({code: 'custom', path: ['reviewed', field], message: 'Invalid field value'});
    }
  }
});
