import { guard } from './lib/auth';
import { NextRequest, NextResponse } from 'next/server';

export async function proxy(request: NextRequest) {
  const publicPage = ["/", "/icon.svg"].includes(request.nextUrl.pathname) && ["GET", "HEAD"].includes(request.method);
  const rejected = publicPage ? null : await guard(request);
  if (rejected) return rejected;
  const response = NextResponse.next();
  response.headers.set('Cache-Control', 'no-store');
  response.headers.set('X-Content-Type-Options', 'nosniff');
  response.headers.set('Referrer-Policy', 'no-referrer');
  response.headers.set('X-Frame-Options', 'DENY');
  return response;
}

export const config = {matcher: ['/((?!api(?:/|$)|_next/static|_next/image).*)']};
