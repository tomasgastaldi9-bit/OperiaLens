import { authorized, denyAccess } from './lib/auth';
import { NextRequest, NextResponse } from 'next/server';

export function proxy(request: NextRequest) {
  if (!authorized(request)) return denyAccess();
  if (request.method === 'POST') {
    const origin = request.headers.get('origin');
    if (['same-site', 'cross-site'].includes(request.headers.get('sec-fetch-site') ?? '') ||
        (origin && ![process.env.OPERIA_WEB_ORIGIN, 'http://' + request.headers.get('host'),
          'https://' + request.headers.get('host')].includes(origin))) {
      return NextResponse.json({detail: 'Invalid request origin'}, {status: 400});
    }
  }
  const response = NextResponse.next();
  response.headers.set('Cache-Control', 'no-store');
  response.headers.set('X-Content-Type-Options', 'nosniff');
  response.headers.set('Referrer-Policy', 'no-referrer');
  response.headers.set('X-Frame-Options', 'DENY');
  return response;
}

export const config = {matcher: ['/((?!_next/static|_next/image).*)']};
