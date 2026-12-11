import { authorized, denyAccess } from '../../../lib/auth';
import { readiness } from '../../../lib/backend';

export async function GET(request: Request) {
  if (!authorized(request)) return denyAccess();
  const ready = await readiness();
  return Response.json({ready}, {status: ready ? 200 : 503, headers: {'Cache-Control': 'no-store'}});
}
