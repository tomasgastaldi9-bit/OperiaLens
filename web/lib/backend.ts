import 'server-only';
import { createHmac } from 'node:crypto';
import { FORMATS, LIMIT, extraction, type Extraction } from './contract';

let active = 0;
export const error = (status: number, detail: string, headers?: HeadersInit) =>
  Response.json({detail}, {status, headers: {'Cache-Control': 'no-store', ...headers}});

export class RequestError extends Error {
  constructor(readonly status: number, message: string) { super(message); }
}

export async function boundedBody(request: Request, limit: number, timeout: number) {
  const declared = request.headers.get('content-length');
  if (declared !== null && !/^\d+$/.test(declared)) throw new RequestError(400, 'Invalid content length');
  if (declared !== null && Number(declared) > limit) throw new RequestError(413, 'File exceeds the upload limit');
  const reader = request.body?.getReader();
  if (!reader) throw new RequestError(400, 'Missing request body');
  const signal = AbortSignal.any([request.signal, AbortSignal.timeout(timeout)]);
  const abort = () => { void reader.cancel().catch(() => {}); };
  signal.addEventListener('abort', abort, {once: true});
  try {
    if (signal.aborted) throw new RequestError(408, 'Upload deadline exceeded');
    const chunks: Uint8Array[] = [];
    let size = 0;
    for (;;) {
      const {done, value} = await reader.read();
      if (signal.aborted) throw new RequestError(408, 'Upload deadline exceeded');
      if (done) break;
      size += value.byteLength;
      if (size > limit) {
        abort();
        throw new RequestError(413, 'File exceeds the upload limit');
      }
      chunks.push(value);
    }
    if (!size || (declared !== null && size !== Number(declared))) throw new RequestError(400, 'Invalid request body');
    return Buffer.concat(chunks, size);
  } finally {
    signal.removeEventListener('abort', abort);
  }
}

export function sign(original: Extraction) {
  const token = process.env.OPERIA_API_TOKEN;
  if (!token) throw new Error('Missing backend token');
  return createHmac('sha256', token).update('operia-review-v1\0').update(JSON.stringify(original)).digest('hex');
}

export async function readiness() {
  if (process.env.OPERIA_OCR === 'embedded') {
    const {access} = await import('node:fs/promises');
    const ready = await access(process.cwd() + '/node_modules/@tesseract.js-data/eng/4.0.0_best_int/eng.traineddata.gz')
      .then(()=>true,()=>false);
    return {ready, numberRecovery: false};
  }
  try {
    const url = process.env.OPERIA_API_URL ?? 'http://127.0.0.1:3000';
    const response = await fetch(new URL('/ready', url), {cache: 'no-store', signal: AbortSignal.timeout(2000)});
    const status = response.ok ? await response.json() : null;
    return {ready: status?.status === 'ready', numberRecovery: status?.number_recovery === true};
  } catch { return {ready: false, numberRecovery: false}; }
}

export async function documentRequest(request: Request, operation: 'extract' | 'preview') {
  const token = process.env.OPERIA_API_TOKEN;
  if (!token) return error(503, 'Service unavailable');
  const mime = request.headers.get('content-type')?.split(';')[0].toLowerCase() ?? '';
  if (!FORMATS.includes(mime) || (request.headers.get('content-encoding') ?? 'identity') !== 'identity') {
    return error(415, 'Unsupported media type');
  }
  if (active >= 4) return error(503, 'Service busy', {'Retry-After': '1'});
  active++;
  try {
    const body = await boundedBody(request, LIMIT, 8000);
    if (process.env.OPERIA_OCR === 'embedded') {
      const {embedded} = await import('./embedded');
      const result = await embedded(body,operation);
      if (!result) return error(422,'Invalid single-page document');
      const headers = new Headers({'Cache-Control':'no-store'});
      if (Buffer.isBuffer(result)) {
        headers.set('Content-Type','image/jpeg');
        return new Response(new Uint8Array(result),{headers});
      }
      headers.set('X-Request-ID',result.request_id);
      return Response.json({original:result,signature:sign(result)},{headers});
    }
    const url = process.env.OPERIA_API_URL ?? 'http://127.0.0.1:3000';
    const signal = AbortSignal.any([request.signal, AbortSignal.timeout(operation === 'extract' ? 36000 : 23000)]);
    let response: Response;
    try {
      response = await fetch(new URL(operation === 'extract' ? '/v1/extract?route=ocr' : '/v1/preview', url), {
        method: 'POST', headers: {'Content-Type': mime, Authorization: 'Bearer ' + token},
        body: new Uint8Array(body), signal, cache: 'no-store', redirect: 'error',
      });
    } catch {
      return signal.aborted ? error(504, 'Processing deadline exceeded') : error(503, 'Service unavailable');
    }
    const headers = new Headers({'Cache-Control': 'no-store'});
    for (const key of ['x-request-id', 'retry-after']) {
      const value = response.headers.get(key);
      if (value) headers.set(key, value);
    }
    if (!response.ok) return Response.json({detail: 'Request could not be completed'}, {status: response.status, headers});
    if (operation === 'preview') {
      headers.set('Content-Type', 'image/jpeg');
      return new Response(response.body, {headers});
    }
    const parsed = extraction.safeParse(await response.json());
    if (!parsed.success) return error(503, 'Unexpected service response');
    return Response.json({original: parsed.data, signature: sign(parsed.data)}, {headers});
  } catch (cause) {
    if (cause instanceof RequestError) return error(cause.status, cause.message);
    return error(503, 'Service unavailable');
  } finally { active--; }
}
