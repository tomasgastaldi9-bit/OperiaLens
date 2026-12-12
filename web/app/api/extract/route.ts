import { guard } from '../../../lib/auth';
import { documentRequest } from '../../../lib/backend';

export async function POST(request: Request) {
  const rejected = await guard(request);
  if (rejected) return rejected;
  return documentRequest(request, 'extract');
}
