import React, { useCallback, useEffect, useState } from 'react';
import { api } from '../lib/api.js';
import { tpGroupLinks } from '../lib/analyze.js';
import Planner from './Planner.jsx';

function Topo({ topo, tp }) {
  const n = topo.n;
  const groups = tpGroupLinks(topo, tp);
  const tone = (tok) => (tok === 'X' ? 'self' : tok.startsWith('NV') ? 'nv' : tok === 'SYS' ? 'sys' : 'pcie');
  return (
    <>
      <h3>GPU interconnect <span className="muted small">(from <code>nvidia-smi topo -m</code>)</span></h3>
      <div className="topo-grid" style={{ gridTemplateColumns: `auto repeat(${n}, 1fr)` }}>
        <div />
        {Array.from({ length: n }, (_, j) => <div key={j} className="hcell head">GPU{j}</div>)}
        {topo.matrix.map((row, i) => (
          <React.Fragment key={i}>
            <div className="hcell head">GPU{i}</div>
            {row.map((tok, j) => <div key={j} className={'hcell topo ' + tone(tok)} title={topo.kinds[i][j]}>{tok}</div>)}
          </React.Fragment>
        ))}
      </div>
      <p className="status">
        {topo.nvlink_pairs.length} NVLink pair(s), {topo.pcie_pairs.length} PCIe/other pair(s).
        {topo.nvlink_pairs.length === 0 && ' No NVLink: the PDF warns tensor parallelism over PCIe often scales poorly, so expect pipeline parallelism or small TP degrees to win here.'}
      </p>
      {groups.length > 0 && (
        <p className="muted small">
          With TP={tp}, our process layout puts tensor-parallel groups on GPUs {groups.map((g) => `{${g.gpus.join(',')}}`).join(' ')}:{' '}
          {groups.map((g) => g.kinds.join(' / ')).join(' ; ')}. Reorder with <code>CUDA_VISIBLE_DEVICES</code> if a TP group spans a slow link.
        </p>
      )}
    </>
  );
}

export default function Readiness({ onGoRuns, caps }) {
  const [model, setModel] = useState('');
  const [tp, setTp] = useState(2);
  const [data, setData] = useState(null);
  const [err, setErr] = useState('');
  const [busy, setBusy] = useState(false);

  const run = useCallback(async () => {
    setBusy(true); setErr('');
    try { setData(await api.readiness(model.trim() || undefined, tp)); } catch (e) { setErr(e.message); }
    setBusy(false);
  }, [model, tp]);
  useEffect(() => { run(); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  async function gpuTests() {
    try { await api.startGpuTests(); onGoRuns?.(); } catch (e) { setErr(e.message); }
  }

  return (
    <>
    <section className="card">
      <span className="label">Hardware — week 1</span>
      <h2>Is this machine ready for the GPU programme?</h2>
      <div className="formgrid">
        <label>Model path or id (optional)<input value={model} onChange={(e) => setModel(e.target.value)} placeholder="local HF directory" /></label>
        <label>TP degree to check<input type="number" min="1" max="8" value={tp} onChange={(e) => setTp(Math.max(1, +e.target.value || 1))} /></label>
        <div className="row"><button onClick={run} disabled={busy}>{busy ? 'Checking…' : 'Re-check'}</button></div>
      </div>
      {err && <p className="status error" role="alert">{err}</p>}
      {data && (
        <>
          {data.ready
            ? <div className="banner ok" role="status"><strong>Ready.</strong> {data.gpu_count} GPUs, NCCL and the required libraries are present. Run the GPU tests, then the programme.</div>
            : <div className="banner warn" role="alert"><strong>Not ready.</strong> {data.blockers.length ? `Blocking: ${data.blockers.join('; ')}.` : 'Needs at least 2 CUDA GPUs.'}{' '}
              {data.gpu_count < 2 && <>The one thing still missing is <strong>GPU access</strong> (≥ 2 GPUs in one machine, PDF p.10).</>}</div>}
          <ul className="checks">
            {data.checks.map((c) => (
              <li key={c.id}>
                <span className={'pill ' + c.status}>{c.status}</span>
                <span><strong>{c.label}</strong> <span className="muted">— {c.detail}</span>{c.fix && c.status !== 'ok' ? <span className="fix"> → {c.fix}</span> : null}</span>
              </li>
            ))}
          </ul>
          {data.gpus.length > 0 && (
            <div className="scroll">
              <table className="nums"><thead><tr><th>GPU</th><th>Name</th><th>Memory used / total (MiB)</th><th>Util.</th><th>Driver</th></tr></thead>
                <tbody>{data.gpus.map((g) => <tr key={g.index}><td>{g.index}</td><td>{g.name}</td><td>{g.mem_used_mib} / {g.mem_total_mib}</td><td>{g.util_pct}%</td><td>{g.driver}</td></tr>)}</tbody></table>
            </div>
          )}
          {data.topology && <Topo topo={data.topology} tp={tp} />}
          <div className="row" style={{ marginTop: '1rem' }}>
            <button onClick={gpuTests}>Run GPU correctness tests</button>
            <button className="secondary" onClick={onGoRuns}>Open Runs</button>
          </div>
        </>
      )}
    </section>
    <Planner modelPath={model.trim()} gpus={data?.gpus} caps={caps} />
    </>
  );
}
