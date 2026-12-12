import { guard } from '../../../lib/auth';
import { timingSafeEqual } from 'node:crypto';
import { FIELDS, exportRequest } from '../../../lib/contract';
import { boundedBody, error, RequestError, sign } from '../../../lib/backend';

function quote(value: string | null) {
  const text = value ?? '';
  const formula = /^[\s\u0000-\u001f]*[=+@-]/.test(text) || /^[\t\r\n]/.test(text);
  const safe = formula && !/^-\d+\.\d{2}$/.test(text) ? "'" + text : text;
  return '"' + safe.replaceAll('"', '""') + '"';
}

export async function POST(request: Request) {
  const rejected = await guard(request);
  if (rejected) return rejected;
  if (request.headers.get('content-type')?.split(';')[0] !== 'application/json') return error(415, 'JSON required');
  try {
    const body = await boundedBody(request, 96 * 1024, 5000);
    const parsed = exportRequest.safeParse(JSON.parse(body.toString('utf8')));
    if (!parsed.success) return error(422, 'Confirm and verify all seven fields with valid values');
    const {original, signature, reviewed, format} = parsed.data;
    if (!timingSafeEqual(Buffer.from(signature, 'hex'), Buffer.from(sign(original), 'hex'))) {
      return error(422, 'Original extraction could not be verified');
    }
    const fields = Object.fromEntries(FIELDS.map(field => [field, {
      ...reviewed[field], corrected: reviewed[field].value !== original.fields[field].value,
      evidence_box: reviewed[field].value === original.fields[field].value ? original.fields[field].evidence_box : null,
    }]));
    const csv = [
      'field,original_value,reviewed_value,verified,corrected,original_evidence_box,reviewed_evidence_box',
      ...FIELDS.map(field => [
        field, original.fields[field].value, fields[field].value, 'true', String(fields[field].corrected),
        JSON.stringify(original.fields[field].evidence_box), JSON.stringify(fields[field].evidence_box),
      ].map(quote).join(',')),
    ].join('\r\n') + '\r\n';
    const output = format === 'json'
      ? JSON.stringify({schema_version: 1, original, human_review: {confirmed: true, fields}}, null, 2)
      : csv;
    return new Response(output, {headers: {
      'Content-Type': format === 'json' ? 'application/json' : 'text/csv; charset=utf-8',
      'Content-Disposition': 'attachment; filename="operia-review.' + format + '"', 'Cache-Control': 'no-store',
    }});
  } catch (cause) {
    if (cause instanceof RequestError) return error(cause.status, cause.message);
    if (cause instanceof SyntaxError) return error(400, 'Invalid export request');
    return error(503, 'Export unavailable');
  }
}
