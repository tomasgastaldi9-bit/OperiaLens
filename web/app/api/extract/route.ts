import { authorized, denyAccess } from '../../../lib/auth';
import { documentRequest } from '../../../lib/backend';

export function POST(request: Request) {
  if (!authorized(request)) return denyAccess();
  return documentRequest(request, 'extract');
}
