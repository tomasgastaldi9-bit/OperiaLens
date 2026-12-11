import { timingSafeEqual, createHash } from 'node:crypto';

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

export function guard(request: Request) {
  if (!authorized(request)) return denyAccess();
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
