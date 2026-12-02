import React, { useEffect, useState } from 'react';
import { api } from '../lib/api.js';
import { fmtDuration, isActive, progress, stageSeconds, tone } from '../lib/autopilot.js';

const fmtParams = (b) => (b < 0.1 ? `${(b * 1000).toFixed(2)} M` : `${b.toFixed(2)} B`);
const g3 = (v) => Number(v).toPrecision(3);
const ICON = { done: '✓', warn: '!', failed: '✕', skipped: '–' };

function useNow(active) {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!active) return undefined;
    const t = setInterval(() => setNow(Date.now() / 1000), 500);
    return () => clearInterval(t);
  }, [active]);
  return now;
}

export default function Autopilot({ caps, ap, refresh, notify, go }) {
  const [err, setErr] = useState('');
  const [opt, setOpt] = useState({ resume: false, no_libs: false, continue_on_test_failure: false });
  const [prev, setPrev] = useState({ n: 4, mem: 24, link: 'nvlink' });
  const active = isActive(ap.state);
  const now = useNow(active);
  const p = progress(ap.stages);
  const preview = ap.mode === 'preview';
  const t = preview && ap.state === 'done' ? { kind: 'idle', headline: 'Preview: nothing was run' } : tone(ap.state);
  const dec = ap.decisions;

  async function start(body, what) {
    setErr('');
    try { await api.startAutopilot(body); notify(`Autopilot started: ${what}`); refresh(); } catch (e) { setErr(e.message); }
  }
  const tiers = dec?.ok ? [['scaling', dec.scaling], ['premise', dec.premise]].filter(([, x]) => x) : [];

  return (
    <>
      <section className="card">
        <span className="label">Hands-free</span>
        <h2>Autopilot</h2>
        <p className="muted">Detects the hardware, decides what fits, runs the GPU correctness tests, then the whole programme, then the analysis. You only need GPU access.
          On a GPU machine run <code>launchers/autopilot.sh</code> (or press the button below); this page then follows it live and loads the results by itself.</p>
        <div className="row">
          <button onClick={() => start({ ...opt }, 'on this machine')} disabled={active || !caps?.cuda}>{caps?.cuda ? 'Start autopilot' : 'Needs GPUs'}</button>
          <button className="secondary" onClick={() => start({ rehearsal: true }, 'CPU rehearsal')} disabled={active}>Rehearse on CPU (tiny model)</button>
          {active && <span className="muted small">running…</span>}
        </div>
        <div className="chips">
          {[['resume', 'resume an earlier run'], ['no_libs', 'skip DeepSpeed / vLLM'], ['continue_on_test_failure', 'continue even if the correctness tests fail (not recommended)']].map(([k, label]) => (
            <label key={k} className="chip"><input type="checkbox" checked={opt[k]} onChange={(e) => setOpt({ ...opt, [k]: e.target.checked })} /> {label}</label>
          ))}
        </div>
        <h3>Preview the plan for a machine you do not have yet</h3>
        <div className="formgrid">
          <label>GPUs<input type="number" min="2" max="8" value={prev.n} onChange={(e) => setPrev({ ...prev, n: +e.target.value })} /></label>
          <label>Memory per GPU (GiB)<input type="number" min="1" max="1024" value={prev.mem} onChange={(e) => setPrev({ ...prev, mem: +e.target.value })} /></label>
          <label>Interconnect<select value={prev.link} onChange={(e) => setPrev({ ...prev, link: e.target.value })}><option value="nvlink">NVLink</option><option value="pcie">PCIe</option><option value="mixed">NVLink pairs, PCIe across</option></select></label>
          <div className="row"><button className="secondary" disabled={active} onClick={() => start({ dry_run: true, assume: `${prev.n}x${prev.mem}:${prev.link}` }, 'preview')}>Preview</button></div>
        </div>
        {err && <p className="status error" role="alert">{err}</p>}
      </section>

      <section className="card">
        <div className="row between">
          <h2>Progress <span className={'pill ' + ({ ok: 'done', run: 'running', warn: 'scripted', fail: 'failed', idle: 'draft' })[t.kind]}>{t.headline}</span></h2>
          {ap.mode && <span className="tag">{ap.mode === 'gpu' ? 'GPU run' : ap.mode}</span>}
        </div>
        {ap.message && <div className={'banner ' + (t.kind === 'ok' ? 'ok' : t.kind === 'idle' ? '' : 'warn')} role="status">{ap.message}</div>}
        <div className={'progress' + (active ? ' running' : '')} role="progressbar" aria-valuenow={p.percent} aria-valuemin="0" aria-valuemax="100" style={{ '--p': p.percent + '%' }}><i /></div>
        <p className="muted small">{p.finished} of {p.total} stages {preview ? 'planned or skipped' : 'finished'}{p.current ? ` · now: ${p.current}` : ''}</p>
        {ap.hardware && (
          <div className="chips">
            <span className="chip static">{ap.hardware.n} GPU{ap.hardware.n === 1 ? '' : 's'}</span>
            <span className="chip static">{ap.hardware.mem_gib ? `${(+ap.hardware.mem_gib).toFixed(0)} GiB each` : 'memory ?'}</span>
            {(ap.hardware.link_classes || []).map((k) => <span key={k} className="chip static">{k}</span>)}
            <span className="chip static muted">{ap.hardware.source}</span>
          </div>
        )}
        <ol className="stepper">
          {ap.stages.map((s) => (
            <li key={s.id} className={'step ' + s.state}>
              <span className="dot" aria-hidden="true">{ICON[s.state] ?? ''}</span>
              <div><strong>{s.label}</strong> <span className="muted small">{s.state === 'pending' ? '' : fmtDuration(stageSeconds(s, now))}</span>
                {s.detail && <div className="muted small">{s.detail}</div>}</div>
            </li>
          ))}
          {!ap.stages.length && <li className="muted">Nothing has run yet.</li>}
        </ol>
        {!preview && (ap.state === 'done' || ap.state === 'partial') && (
          <div className="row"><button onClick={() => go('Results')}>Open results</button><button className="secondary" onClick={() => go('Report')}>Write the report</button></div>
        )}
      </section>

      {dec?.ok && (
        <section className="card">
          <span className="label">Why these choices</span>
          <h2>What the autopilot decided</h2>
          <ul className="notes-list">{dec.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
          {tiers.length > 0 && (
            <div className="scroll"><table className="nums"><thead><tr><th>Tier</th><th>Model shape</th><th>Params</th><th>Batch</th><th>Seq</th><th>Micro-batches</th><th>One GPU (GiB)</th><th>Best split</th></tr></thead>
              <tbody>{tiers.map(([k, x]) => <tr key={k}><td>{k}</td><td>{x.preset}</td><td>{fmtParams(x.params_b)}</td><td>{x.batch}</td><td>{x.seq}</td><td>{x.micro.join(', ')}</td><td>{g3(x.one_gpu_gib)}</td><td>{x.best_split ? `TP${x.best_split.tp}×PP${x.best_split.pp} · ${g3(x.best_split.gib_per_gpu)} GiB/GPU` : '—'}</td></tr>)}</tbody></table></div>
          )}
          {ap.commands?.length > 0 && (
            <details><summary className="small">Commands {ap.mode === 'preview' ? 'it would run' : 'it ran'} ({ap.commands.length})</summary><pre className="log">{ap.commands.join('\n')}</pre></details>
          )}
        </section>
      )}
    </>
  );
}
