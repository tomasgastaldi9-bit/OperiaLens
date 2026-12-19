'use client';

import { Brand } from "./brand";
import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { FIELDS, LABELS, LIMIT, UPLOAD_MIB, fileMime, valueSchemas, type Extraction, type Field } from '../lib/contract';
import { datePilotCsv, type DatePilotRow } from '../lib/date-pilot';
import edgeReview from '../lib/invoice-edge-review.json';
import { DocumentView } from './document-view';
import { Icon } from './icon';

type Result = {original: Extraction; signature: string};
type Draft = Record<Field, {value: string; verified: boolean}>;
type Phase = 'preview' | 'extract';
type Problem = {message: string; status?: number; requestId?: string; retryAt?: number; phase?: Phase};
const MAX_ATTEMPTS = 3;
const messages: Record<number, string> = {
  400: 'The upload could not be read. Choose the document again.',
  401: 'Authentication failed. Check access before trying again.',
  408: 'The upload timed out. Try again when your connection is stable.',
  413: 'This document exceeds the size limit.',
  415: 'Choose a PDF, PNG, JPEG or TIFF document.',
  422: 'The service could not read this file. Check that it is a supported single-page document.',
  503: 'The service is busy. Try again when a worker is available.',
  504: 'Processing exceeded the time limit. You can retry this document.',
};

function retryDelay(value: string | null) {
  if (!value) return 1000;
  const duration = /^\d+$/.test(value) ? Number(value) * 1000 : Date.parse(value) - Date.now();
  return Number.isFinite(duration) ? Math.max(1000, duration) : 1000;
}

const noSubscribe = () => () => {};
function getPilotMode(): DatePilotRow['mode'] | undefined {
  if (process.env.NEXT_PUBLIC_OPERIA_DATE_PILOT !== '1') return undefined;
  const mode = new URLSearchParams(window.location.search).get('datePilot');
  return mode === 'on' || mode === 'off' ? mode : undefined;
}
function getEdgeReviewTrial() {
  return new URLSearchParams(window.location.search).get('numberEdgeReview') === '1';
}

export function Workspace() {
  const [file, setFile] = useState<File>();
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState<Result>();
  const [draft, setDraft] = useState<Draft>();
  const [selected, setSelected] = useState<Field>('total');
  const [confirmed, setConfirmed] = useState(false);
  const [problem, setProblem] = useState<Problem>();
  const [busy, setBusy] = useState<Phase>();
  const [exporting, setExporting] = useState(false);
  const [exportNote, setExportNote] = useState('');
  const [ready, setReady] = useState<boolean>();
  const [numberRecovery, setNumberRecovery] = useState<boolean>();
  const [dragging, setDragging] = useState(false);
  const [now, setNow] = useState(0);
  const [attempts, setAttempts] = useState(0);
  const generation = useRef(0);
  const controller = useRef<AbortController>(null);
  const active = useRef(false);
  const input = useRef<HTMLInputElement>(null);
  const previewUrl = useRef("");
  const pilotMode = useSyncExternalStore(noSubscribe, getPilotMode, () => undefined);
  const edgeReviewTrial = useSyncExternalStore(noSubscribe, getEdgeReviewTrial, () => false);
  const [pilotRows, setPilotRows] = useState<DatePilotRow[]>([]);
  const clock = useRef<{start: number; visible?: number; verified?: number} | undefined>(undefined);

  useEffect(() => {
    if (draft && result && clock.current && clock.current.visible === undefined) {
      clock.current.visible = performance.now();
    }
  }, [draft, result]);

  useEffect(() => {
    const aborter = new AbortController();
    void fetch('/api/ready', {signal: aborter.signal}).then(async response => {
      const status = response.ok ? await response.json() : null;
      if (aborter.signal.aborted) return;
      setReady(response.ok);
      setNumberRecovery(response.ok ? status?.numberRecovery === true : undefined);
    }).catch(() => {
      if (!aborter.signal.aborted) setReady(false);
    });
    return () => { aborter.abort(); controller.current?.abort(); URL.revokeObjectURL(previewUrl.current); };
  }, []);
  useEffect(() => {
    if (!problem?.retryAt) return;
    const timer = window.setInterval(() => setNow(Date.now()), 250);
    return () => window.clearInterval(timer);
  }, [problem?.retryAt]);

  function reset() {
    generation.current++;
    clock.current = undefined;
    controller.current?.abort();
    active.current = false;
    setBusy(undefined);
    setFile(undefined);
    URL.revokeObjectURL(previewUrl.current);
    previewUrl.current = "";
    setPreview("");
    setResult(undefined);
    setDraft(undefined);
    setConfirmed(false);
    setExporting(false);
    setExportNote('');
    setProblem(undefined);
    setAttempts(0);
  }

  async function send(phase: Phase, document: File, count: number) {
    if (active.current) return;
    const id = generation.current;
    if (pilotMode && phase === 'extract') clock.current = {start: performance.now()};
    const aborter = new AbortController();
    controller.current = aborter;
    active.current = true;
    setBusy(phase);
    setProblem(undefined);
    setAttempts(count);
    const signal = AbortSignal.any([aborter.signal, AbortSignal.timeout(phase === 'extract' ? 48000 : 35000)]);
    try {
      const response = await fetch('/api/' + phase, {method: 'POST', body: document,
        headers: {'Content-Type': fileMime(document.name) ?? 'application/octet-stream'}, signal});
      if (!response.ok) {
        const status = response.status;
        let message = messages[status] ?? 'The service returned an unexpected response.';
        const retryAt = [408, 503, 504].includes(status) && count < MAX_ATTEMPTS
          ? Date.now() + retryDelay(response.headers.get('Retry-After')) : undefined;
        if (status === 503) {
          const available = await fetch('/api/ready', {signal: AbortSignal.any([signal, AbortSignal.timeout(3500)])})
            .then(res => res.ok).catch(() => false);
          if (id !== generation.current) return;
          setReady(available);
          if (!available) message = 'The extraction service is unavailable. Try again when it is ready.';
        }
        if (id !== generation.current) return;
        setNow(Date.now());
        setProblem({message, status, retryAt, phase, requestId: response.headers.get('X-Request-ID') ?? undefined});
        return;
      }
      if (phase === 'preview') {
        const image = await response.blob();
        if (id === generation.current) {
          previewUrl.current = URL.createObjectURL(image);
          setPreview(previewUrl.current);
          setAttempts(0);
        }
      } else {
        const extracted: Result = await response.json();
        if (id !== generation.current) return;
        setResult(extracted);
        setDraft(Object.fromEntries(FIELDS.map(field => [field, {
          value: extracted.original.fields[field].value ?? '', verified: false,
        }])) as Draft);
      }
      if (id === generation.current) setReady(true);
    } catch {
      if (id !== generation.current || aborter.signal.aborted) return;
      setNow(Date.now());
      setProblem({message: messages[504], status: 504, phase,
        retryAt: count < MAX_ATTEMPTS ? Date.now() + 1000 : undefined});
    } finally {
      if (id === generation.current) { active.current = false; setBusy(undefined); }
    }
  }

  function choose(document: File) {
    reset();
    if (!fileMime(document.name)) { setProblem({message: messages[415], status: 415}); return; }
    if (!document.size) { setProblem({message: 'This file is empty.', status: 400}); return; }
    if (document.size > LIMIT) { setProblem({message: messages[413], status: 413}); return; }
    setFile(document);
    void send('preview', document, 1);
  }

  async function sample(name: string) {
    const type = fileMime(name);
    if (!type) return;
    reset();
    const id = generation.current;
    try {
      const response = await fetch('/samples/' + name, {signal: AbortSignal.timeout(5000)});
      if (!response.ok) throw new Error('Sample unavailable');
      const bytes = await response.blob();
      if (id === generation.current) choose(new File([bytes], name, {type}));
    } catch {
      if (id === generation.current) setProblem({message: 'The sample could not be loaded.'});
    }
  }

  function change(field: Field, value: string, verified: boolean, eventTime: number) {
    if (pilotMode && field === 'date' && clock.current) {
      clock.current.verified = verified ? eventTime : undefined;
    }
    setDraft(current => current && ({...current, [field]: {value, verified}}));
    setConfirmed(false);
    setExportNote('');
  }

  const count = draft ? FIELDS.filter(field => draft[field].verified).length : 0;
  const current = result?.original.fields[selected];
  const corrected = draft && current && (draft[selected].value.trim() || null) !== current.value;
  const delay = Math.max(0, Math.ceil(((problem?.retryAt ?? 0) - now) / 1000));

  async function download(format: 'json' | 'csv') {
    if (!confirmed || !result || !draft || exporting) return;
    const id = generation.current;
    setExporting(true);
    setExportNote('');
    try {
      const reviewed = Object.fromEntries(FIELDS.map(field => [field, {...draft[field], value: draft[field].value.trim() || null}]));
      const response = await fetch('/api/export', {method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({...result, reviewed, confirmed, format}), signal: AbortSignal.timeout(8000)});
      if (!response.ok) throw new Error('Export rejected');
      const blob = await response.blob();
      if (id !== generation.current) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'operia-review.' + format;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      if (pilotMode && file && clock.current) {
        const caseId = /^([AB]0[1-6])\.(?:jpg|pdf)$/.exec(file.name)?.[1];
        const {start, visible, verified} = clock.current;
        const exportedDate = reviewed.date.value;
        if (caseId && visible !== undefined && verified !== undefined && verified >= visible) {
          const extractionMs = Math.round(visible - start);
          const reviewMs = Math.round(verified - visible);
          const row: DatePilotRow = {caseId, mode: pilotMode, extractionMs, reviewMs,
            totalMs: extractionMs + reviewMs, suggested: result.original.fields.date.value !== null,
            edited: exportedDate !== result.original.fields.date.value, exportedDate};
          setPilotRows(rows => [...rows.filter(prior => prior.caseId !== caseId), row]);
        }
      }
      setExportNote(format.toUpperCase() + ' exported.');
    } catch {
      if (id === generation.current) setExportNote('Export failed. Confirm the review and try again.');
    } finally { if (id === generation.current) setExporting(false); }
  }

  function downloadPilot() {
    const url = URL.createObjectURL(new Blob([datePilotCsv(pilotRows)], {type: 'text/csv'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = `operia-date-pilot-${pilotMode}.csv`;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  return <>
    <header className="topbar">
      <div className="top-inner">
        <Brand />
        <div className="service"><span data-ready={ready}/>{ready === undefined ? 'Checking service' : ready ? 'Service ready' : 'Service unavailable'}</div>
      </div>
    </header>
    <main className="workspace">
      <div className="intro">
        <div><h1>Invoice review</h1><p>Extract invoice fields, inspect the evidence, and verify every value before export.</p></div>
        {file && <button className="secondary" onClick={() => input.current?.click()}><Icon name="upload" size={16}/> Replace document</button>}
      </div>
      {pilotMode && <div className="review-action">
        <p>Date pilot · {pilotRows.length} exported cases recorded</p>
        <button className="secondary" disabled={!pilotRows.length} onClick={downloadPilot}>Download pilot CSV</button>
      </div>}
      {edgeReviewTrial && <section className="samples number-samples" aria-label="Invoice number examples">
        <div>
          <strong>Try invoice number recovery</strong>
          <p>{numberRecovery === false
            ? 'Recovery is disabled on this service. The examples use the standard extractor.'
            : 'Choose a synthetic invoice, then extract its fields.'}</p>
        </div>
        <button type="button" className="secondary" onClick={() => void sample('number-recovery.png')}>Recoverable number</button>
        <button type="button" className="secondary" onClick={() => void sample('number-cutoff.png')}>Cropped number</button>
        <button type="button" className="secondary" onClick={() => void sample('number-complete.png')}>Complete number near the edge</button>
      </section>}
      <input type="file" className="sr-only" aria-label="Invoice file" ref={input} accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff"
        onChange={event => {const document = event.target.files?.[0]; event.target.value = ''; if (document) choose(document);}}/>
      <div className="surface">
        <section className="document-column" aria-label="Document">
          {file ? <div className="filename"><Icon name="document" size={18}/><span>{file.name}</span>
            <button onClick={reset} aria-label="Remove document">Remove</button></div> : null}
          {preview ? <DocumentView key={preview} url={preview} box={!corrected && current ? current.evidence_box : null}/> :
            <div className={'dropzone' + (dragging ? ' dragging' : '')}
              onDragOver={event => {event.preventDefault(); setDragging(true);}} onDragLeave={() => setDragging(false)}
              onDrop={event => {event.preventDefault(); setDragging(false); const document = event.dataTransfer.files[0]; if (document) choose(document);}}>
              <div className="upload-icon"><Icon name="upload" size={25}/></div>
              <h2>{busy === 'preview' ? 'Preparing document…' : 'Upload an invoice'}</h2>
              <p>Drag and drop a single-page document here.</p>
              <button className="primary" onClick={() => input.current?.click()}>Choose file</button>
              <span className="formats">PDF, PNG, JPEG or TIFF · Up to {UPLOAD_MIB} MiB</span>
            </div>}
          {problem && <div className="problem" role="alert">
            <Icon name="info" size={18}/><div><strong>{problem.message}</strong>
              {problem.requestId && <div className="mono">Request {problem.requestId}</div>}
              {problem.retryAt && file && problem.phase &&
                <button className="secondary" disabled={delay > 0 || !!busy} onClick={() => void send(problem.phase!, file, attempts + 1)}>
                  {delay > 0 ? 'Retry in ' + delay + 's' : 'Retry ' + (problem.phase === 'preview' ? 'preview' : 'extraction')}
                </button>}
            </div></div>}
          {!file && <div className="samples">
            <div><strong>Try an example</strong><p>Synthetic invoices ready to review.</p></div>
            <button className="secondary" onClick={() => void sample('digital-invoice.pdf')}>Digital PDF <Icon name="arrow" size={14}/></button>
            <button className="secondary" onClick={() => void sample('scanned-invoice.pdf')}>Scanned PDF <Icon name="arrow" size={14}/></button>
          </div>}
        </section>
        <section className="review-column" aria-label="Extracted fields">
          <div className="review-heading"><div><h2>Extracted fields</h2><p>{draft ? count + ' of 7 fields verified' : 'Seven fields to review'}</p></div>
            <span className="review-badge"><Icon name="info" size={14}/> Review required</span>
          </div>
          {!draft || !result ? <>
            <div className="placeholder-fields">{FIELDS.map(field => <div key={field}><span>{LABELS[field]}</span><span>—</span></div>)}</div>
            <div className="review-action">
              <p>{busy === 'extract' ? 'Reading the document with OCR…' : 'Run extraction to review values and their supporting evidence.'}</p>
              <button className="primary" disabled={!preview || !!busy || !!problem} onClick={() => file && void send('extract', file, 1)}>
                {busy === 'extract' ? 'Extracting…' : 'Extract fields'} <Icon name="arrow" size={16}/>
              </button>
            </div>
          </> : <>
            <div className="field-list">{FIELDS.map(field => {
              const original = result.original.fields[field];
              const entry = draft[field];
              const value = entry.value.trim() || null;
              const edited = value !== original.value;
              const valid = valueSchemas[field].nullable().safeParse(value).success;
              const canShowNumberNote = edgeReviewTrial && field === 'invoice_number' && !entry.verified
                && result.original.document_kind === 'image';
              const checkFullNumber = canShowNumberNote && original.value !== null && original.evidence_box !== null
                && result.original.coordinates.width - original.evidence_box[2] <= edgeReview.rightMargin;
              const labelFound = original.abstention_reason === 'invoice_number_label_found';
              const checkRightEdge = original.abstention_reason === 'invoice_number_check_right_edge';
              const labelReview = canShowNumberNote && original.value === null && (labelFound || checkRightEdge);
              const edgeNoteId = checkFullNumber || labelReview ? 'invoice-number-edge-review' : undefined;
              return <div className="field" data-selected={selected === field} key={field}>
                <div className="field-title"><button className="field-label" onClick={() => setSelected(field)} aria-pressed={selected === field}>{LABELS[field]}</button>
                  <span className={'field-state ' + (edited ? 'edited' : '')}>{entry.verified ? 'Verified'
                    : checkFullNumber || (labelReview && checkRightEdge) ? 'Check for cutoff'
                    : edited ? 'Corrected' : labelReview ? 'Check invoice number' : original.value === null ? 'No answer' : 'Extracted'}</span></div>
                <div className="field-controls"><input aria-label={LABELS[field] + ' value'} placeholder="No value" value={entry.value}
                  aria-invalid={!valid} aria-describedby={edgeNoteId} onFocus={() => setSelected(field)}
                  onChange={event => change(field, event.target.value, false, event.timeStamp)}/>
                  <label className="verify"><input type="checkbox" aria-label={'Verify ' + LABELS[field]} checked={entry.verified}
                    disabled={!valid} aria-describedby={edgeNoteId}
                    onChange={event => change(field, entry.value, event.target.checked, event.timeStamp)}/> Verify</label></div>
                {checkFullNumber && <p className="field-note" id={edgeNoteId}>
                  The number is close to the image edge. Check that it is complete, correct it, or clear it if you can’t verify it.
                </p>}
                {labelReview && <p className="field-note" id={edgeNoteId}>{checkRightEdge
                  ? 'Check the right edge of the image. Enter the full number if visible, or upload a more complete image.'
                  : 'The invoice number label was found. Enter the full number from the document if you can verify it.'}</p>}
                {!valid && <div className="field-note invalid">Enter a valid value or leave blank and verify the absence.</div>}
                {edited && <div className="field-note">Original: {original.value ?? 'No answer'} · No evidence assigned to correction</div>}
                {!edited && original.value === null && !labelReview && <div className="field-note">
                  {labelFound || checkRightEdge ? 'No model answer' : original.abstention_reason?.replaceAll('_', ' ') ?? 'No model answer'}
                </div>}
              </div>;
            })}</div>
            <div className="review-action">
              <label className="confirm"><input type="checkbox" disabled={count !== 7} checked={confirmed}
                onChange={event => setConfirmed(event.target.checked)}/> I confirm my review of all seven fields.</label>
              <div className="export-buttons">
                <button className="primary" disabled={!confirmed || exporting} onClick={() => void download('json')}><Icon name="download" size={16}/> Export JSON</button>
                <button className="secondary" disabled={!confirmed || exporting} onClick={() => void download('csv')}>Export CSV</button>
              </div>
              <div className="field-note" role="status">{exportNote || 'Exports keep model output and human review separate.'}</div>
            </div>
          </>}
        </section>
      </div>
      <footer><span><Icon name="lens" size={15}/> Operia Lens</span><span>Documents aren’t stored · Human review required</span></footer>
    </main>
  </>;
}
