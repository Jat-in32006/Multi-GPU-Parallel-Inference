import React, { useRef, useState } from 'react';
import { parseJsonl, isBench, isComm } from '../lib/analyze.js';
import { loadBundledSample } from '../lib/sample.js';

// Reads result files in the browser only (nothing is uploaded anywhere).
export default function Loader({ onLoad, onClear, counts, notify }) {
  const input = useRef(null);
  const [msg, setMsg] = useState('');
  const [drag, setDrag] = useState(false);

  async function ingest(files) {
    const rows = [];
    const comm = [];
    const problems = [];
    for (const f of files) {
      const { records, errors } = parseJsonl(await f.text());
      errors.forEach((e) => problems.push(`${f.name}: ${e}`));
      for (const r of records) {
        if (isComm(r)) comm.push(r);
        else if (isBench(r)) rows.push(r);
        else problems.push(`${f.name}: record skipped (not a benchmark or comm-microbench record)`);
      }
    }
    onLoad({ rows, comm, origin: 'files' });
    notify?.(`Loaded ${rows.length} benchmark and ${comm.length} microbenchmark records`, rows.length || comm.length ? 'ok' : 'warn');
    setMsg(`Loaded ${rows.length} benchmark and ${comm.length} microbenchmark records from ${files.length} file(s).` + (problems.length ? ` ${problems.length} problem(s): ${problems.slice(0, 3).join('; ')}` : ''));
  }

  function loadSample() {
    const { rows, comm } = loadBundledSample();
    onLoad({ rows, comm, origin: 'sample' });
    notify?.('Loaded the bundled CPU sample (not GPU performance)', 'warn');
    setMsg(`Loaded the bundled CPU/gloo sample: ${rows.length} benchmark + ${comm.length} microbenchmark records (real runs of a tiny model on CPU, not GPU performance).`);
  }

  return (
    <section className={'card loader' + (drag ? ' drag' : '')}
      onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); ingest([...e.dataTransfer.files]); }}>
      <div className="grid-bg" aria-hidden="true" />
      <span className="label">01 — Input</span>
      <h2>Load results</h2>
      <p className="muted">
        Drop <code>raw.jsonl</code> (from <code>bench/run_bench.py</code>, <code>sweep.py</code>, <code>run_all.py</code>) and{' '}
        <code>comm.jsonl</code> (from <code>comm_microbench.py</code>) here, or pick files. Files stay in your browser.
      </p>
      <div className="row">
        <button onClick={() => input.current.click()}>Choose files…</button>
        <button className="secondary" onClick={loadSample}>Load bundled CPU/gloo sample</button>
        <button className="ghost" onClick={() => { onClear(); setMsg(''); }} disabled={!counts.rows && !counts.comm}>Clear</button>
        <input ref={input} type="file" multiple accept=".jsonl,.json,.txt" hidden
          onChange={(e) => { ingest([...e.target.files]); e.target.value = ''; }} />
      </div>
      {msg && <p className="status" role="status">{msg}</p>}
    </section>
  );
}
