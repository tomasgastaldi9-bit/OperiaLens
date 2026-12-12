import type { Metadata } from 'next';
import "@fontsource-variable/geist";
import './globals.css';

export const metadata: Metadata = {title: 'Operia Lens | Invoice review', description: 'Evidence-based invoice review by Operia Dev'};
export default function Layout({children}: {children: React.ReactNode}) {
  return <html lang="es"><body>{children}</body></html>;
}
