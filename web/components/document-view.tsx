import { useState } from 'react';
import { Icon } from './icon';

export function DocumentView({url, box}: {url: string; box: [number, number, number, number] | null}) {
  const [zoom, setZoom] = useState(100);
  const bounds = box && {left: box[0] / 7.6 + '%', top: box[1] / 5.1 + '%',
    width: (box[2] - box[0]) / 7.6 + '%', height: (box[3] - box[1]) / 5.1 + '%'};
  return <>
    <div className="preview-toolbar">
      <span><Icon name="document" size={16}/> <strong>Document preview</strong></span>
      <div className="zoom" aria-label="Zoom controls">
        <button aria-label="Zoom out" onClick={() => setZoom(v => Math.max(75, v - 25))} disabled={zoom === 75}>−</button>
        <button aria-label="Reset zoom" onClick={() => setZoom(100)}>{zoom}%</button>
        <button aria-label="Zoom in" onClick={() => setZoom(v => Math.min(200, v + 25))} disabled={zoom === 200}>+</button>
      </div>
    </div>
    <div className="canvas">
      <div className="paper" style={{width: zoom + '%'}}>
        {/* eslint-disable-next-line @next/next/no-img-element -- the worker returns a private object URL */}
        <img src={url} alt="Original document rendered for OCR" />
        {bounds && <div data-testid="evidence" aria-label="Original model evidence" className="evidence" style={bounds}/>}
      </div>
    </div>
  </>;
}
