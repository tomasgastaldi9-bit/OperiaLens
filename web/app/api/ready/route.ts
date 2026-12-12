import { guard } from '../../../lib/auth';
import { readiness } from '../../../lib/backend';

export async function GET(request: Request) {
  const rejected = await guard(request);
  if (rejected) return rejected;
  const ready = await readiness();
  return Response.json({ready}, {status: ready ? 200 : 503, headers: {'Cache-Control': 'no-store'}});
}
