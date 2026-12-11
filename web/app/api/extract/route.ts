import { guard } from '../../../lib/auth';
import { documentRequest } from '../../../lib/backend';

export function POST(request: Request) {
  const rejected = guard(request);
  if (rejected) return rejected;
  return documentRequest(request, 'extract');
}
