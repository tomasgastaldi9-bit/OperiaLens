'use client';

import { useRef, useState } from 'react';
import { Icon } from './icon';

const values = ['Northstar', 'INV-2048', '12 May 2026', 'USD', '2,000.00', '420.00', '2,420.00'];
const names = ['Proveedor', 'Nº de factura', 'Fecha', 'Moneda', 'Subtotal', 'Impuestos', 'Total'];

function Invoice({active}: {active?: number}) {
  function field(i:number) {
    return <mark data-field={i} data-lit={active === undefined ? [1,2,6].includes(i) : active === i}>{values[i]}</mark>;
  }
  return <div className="bill" lang="en">
    <div className="billHead"><strong><i/>{field(0)}</strong> INVOICE</div>
    <div className="billRow"><span>Invoice number<br/>{field(1)}</span><span>Invoice date<br/>{field(2)}</span></div>
    <div className="billRow"><span>Bill to<br/><b>Forma Studio</b></span><span>Currency<br/>{field(3)}</span></div>
    <div className="items">
      <div><span>Description</span><span>Qty</span>Amount</div>
      <div><span>Product design</span><span>1</span>1,200.00</div>
      <div><span>Development</span><span>1</span>800.00</div>
    </div>
    <div className="sums"><div>Subtotal {field(4)}</div><div>Tax (21%) {field(5)}</div><div>Total <span>$ {field(6)}</span></div></div>
    <div className="barcode"/>
  </div>;
}

export function Demo({children}: {children: React.ReactNode}) {
  const [paused, setPaused] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const [active,setActive] = useState(6);
  return <>
    <div className="pitch">{children}<div className="actions">
    <button className="try" onClick={()=>dialog.current?.showModal()}>Probar demo <Icon name="arrow"/></button>
      <a href="#proceso" className="how"><Icon name="play"/>Cómo funciona</a></div></div>
    <div className="scene" data-paused={paused}>
    <div className="art" aria-hidden="true">
      <Invoice/>
      <div className="laser"/>
      {[1,2,6].map((n,i)=><div key={n} className={'tag tag'+i}>
        <Icon name={['document','calendar','money'][i]}/>
        <span>{names[n]}<strong>{n===6?'$ ':''}{values[n]}</strong></span>
        <Icon name="check"/>
      </div>)}
    </div>
    <button className="scanToggle" aria-label={paused ? 'Reanudar escaneo' : 'Pausar escaneo'}
      onClick={() => setPaused(!paused)}>
      <svg aria-hidden="true" width="14" height="14" viewBox="0 0 16 16" fill="currentColor">
        <path d={paused ? 'M4 2L14 8L4 14Z' : 'M3 2h3v12H3zM10 2h3v12h-3z'}/>
      </svg>
    </button>
    </div>
    <dialog ref={dialog} aria-labelledby="demoTitle">
      <button aria-label="Cerrar" onClick={()=>dialog.current?.close()}>×</button>
      <h2 id="demoTitle">Verificá cada dato</h2>
      <p>Elegí un campo para ubicarlo en esta factura de ejemplo.</p>
      <div className="compare">
        <div className="sheet"><Invoice active={active}/></div>
        <div className="choices">{names.map((name,i)=><button key={name} aria-pressed={active===i} onClick={()=>setActive(i)}>{name}<strong>{values[i]}</strong></button>)}</div>
      </div>
    </dialog>
  </>;
}
