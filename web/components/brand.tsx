import Link from 'next/link';

export function Brand() {
  return <Link href="/" prefetch={false} className="brand" aria-label="Operia Lens">
    <span className="brand-icon" />
    <span>Operia <b>Lens</b></span>
  </Link>;
}
