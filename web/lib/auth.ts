import { timingSafeEqual, createHash, createHmac } from 'node:crypto';

export function authorized(request: Request) {
  const password = process.env.OPERIA_WEB_PASSWORD;
  if (!password || password.length < 16) return false;
  const username = process.env.OPERIA_WEB_USER ?? 'reviewer';
  const supplied = request.headers.get('authorization') ?? '';
  const expected = 'Basic ' + Buffer.from(username + ':' + password).toString('base64');
  const hash = (value: string) => createHash('sha256').update(value).digest();
  return timingSafeEqual(hash(supplied), hash(expected));
}

export function denyAccess() {
  return new Response('Authentication required', {status: 401, headers: {
    'WWW-Authenticate': 'Basic realm="Operia Lens", charset="UTF-8"', 'Cache-Control': 'no-store',
  }});
}

async function reviewerAccess(request: Request) {
  const url = process.env.SUPABASE_URL;
  if (!url && process.env.OPERIA_OCR !== 'embedded') return authorized(request);
  const token = process.env.OPERIA_API_TOKEN;
  const apikey = process.env.SUPABASE_PUBLISHABLE_KEY;
  if (!url || !token || !apikey) throw new Error('Access configuration incomplete');
  const auth = request.headers.get('authorization');
  if (!auth?.startsWith('Basic ')) return false;
  const pair = Buffer.from(auth.slice(6), 'base64').toString();
  if (!/^reviewer:[A-Za-z0-9_-]{43}$/.test(pair)) return false;
  const proof = createHmac('sha256', token).update('lens-access:' + pair.slice(9)).digest('hex');
  const path = new URL(request.url).pathname;
  const operation = path.startsWith('/samples/') ? 'sample' : path.split('/').pop();
  const response = await fetch(new URL('/rest/v1/rpc/lens_access', url), {
    method:'POST', headers:{apikey, 'Content-Type':'application/json'},
    body:JSON.stringify({proof, operation}), cache:'no-store', redirect:'error',
    signal:AbortSignal.timeout(6000),
  });
  if (!response.ok) throw new Error('Access check failed');
  return await response.json() === true;
}

export async function guard(request: Request) {
  try {
    if (!await reviewerAccess(request)) return denyAccess();
  } catch {
    return new Response('Access service unavailable', {status:503, headers:{'Cache-Control':'no-store'}});
  }
  if (request.method !== 'POST') return null;
  const origin = request.headers.get('origin');
  const host = request.headers.get('host');
  const allowed = [process.env.OPERIA_WEB_ORIGIN, 'http://' + host, 'https://' + host];
  if (['same-site', 'cross-site'].includes(request.headers.get('sec-fetch-site') ?? '') ||
      (origin && !allowed.includes(origin))) {
    return Response.json({detail: 'Invalid request origin'}, {status: 400, headers: {'Cache-Control': 'no-store'}});
  }
  return null;
}
