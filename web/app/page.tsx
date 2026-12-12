import { UPLOAD_MIB } from '../lib/contract';
import { Brand } from '../components/brand';
import { Icon } from '../components/icon';
import { Demo } from '../components/demo';
import './landing.css';

const url = 'https://lens.operia.website';
const title = 'Operia Lens | Revisión de facturas con IA';
const description = 'Extraé datos de tus facturas, verificá cada valor en el documento original y exportá los resultados a CSV o JSON.';
export const metadata = {title, description, alternates: {canonical: url}, openGraph: {title, description, url, locale:'es_AR'}};

const steps = [
  ['upload', 'Subí una factura', 'Elegí un PDF o una imagen de una página. Lens busca siete datos, desde el proveedor hasta el total.'],
  ['scan', 'Verificá los datos', 'Seleccioná un campo para verlo en la factura. Corregí los valores y completá los que quedaron en blanco.'],
  ['download', 'Exportá el resultado', 'Confirmá la revisión y descargá un CSV para tu planilla o un JSON para tu sistema.'],
];
const questions = [
  ['¿Qué documentos puedo usar?', 'Podés subir facturas de una página en PDF, PNG, JPEG o TIFF de hasta ' + UPLOAD_MIB + ' MiB. Esta versión se evaluó con facturas sintéticas en inglés y admite USD y EUR.'],
  ['¿Qué pasa si Lens no reconoce un dato?', 'El campo puede quedar vacío. Podés leer el original y completarlo antes de confirmar la revisión.'],
  ['¿Dónde se procesa la factura?', 'El servidor de Operia Lens procesa el documento con OCR y un modelo local. La aplicación no guarda tus facturas.'],
  ['¿Necesito una cuenta?', 'La demo usa una factura ficticia y está abierta a todos. Para procesar documentos propios necesitás las credenciales de tu instalación.'],
];

export default function Page() {
  return <div className="site">
    <header><div className="wrap bar">
      <Brand/>
      <nav><a href="#proceso">Cómo funciona</a><a href="#usos">Casos de uso</a><a href="#preguntas">Preguntas frecuentes</a></nav>
      <a className="enter" href="/review">Ingresar <Icon name="external" size={16}/></a>
    </div></header>
    <main>
      <section className="hero"><div className="wrap split">
        <Demo>
          <div className="kicker"><i/> Inteligencia documental</div>
          <h1>Cada dato,<br/><em>en foco.</em></h1>
          <p>Extraé datos de tus facturas con IA y verificá cada valor en el documento original.</p>
        </Demo>
      </div></section>
      <section id="proceso" className="wrap block">
        <h2>Cómo funciona</h2>
        <div className="steps">{steps.map(([icon,label,copy],i) =>
          <article key={icon}><div><Icon name={icon} size={25}/> 0{i+1}</div><h3>{label}</h3><p>{copy}</p></article>)}</div>
      </section>
      <section id="usos"><div className="wrap block">
        <h2>Casos de uso</h2>
        <div className="steps">{[
          ['Estudios contables','Cotejá subtotal, impuestos y total antes de cargar la factura en tu planilla.'],
          ['Administración','Revisá proveedor, fecha y número de factura al registrar una compra.'],
          ['Finanzas','Confirmá la moneda y el importe de cada pago contra el comprobante original.'],
        ].map(([label,copy])=><article key={label}><h3>{label}</h3><p>{copy}</p></article>)}</div>
      </div></section>
      <section className="wrap block faq" id="preguntas"><h2>Preguntas frecuentes</h2>
        <div>{questions.map(([q,a])=><details key={q}><summary>{q}</summary><p>{a}</p></details>)}</div>
      </section>
    </main>
    <footer className="wrap"><Brand/><a href="https://operia.website">Operia Dev ↗</a></footer>
  </div>;
}
