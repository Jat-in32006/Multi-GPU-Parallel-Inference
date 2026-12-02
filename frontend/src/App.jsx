import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import Loader from './components/Loader.jsx';
import EnvPanel from './components/EnvPanel.jsx';
import SummaryTable from './components/SummaryTable.jsx';
import Charts from './components/Charts.jsx';
import CommCharts from './components/CommCharts.jsx';
import Checklist from './components/Checklist.jsx';
import WeekTracker from './components/WeekTracker.jsx';
import Runs from './components/Runs.jsx';
import Stages from './components/Stages.jsx';
import Readiness from './components/Readiness.jsx';
import Report from './components/Report.jsx';
import Autopilot from './components/Autopilot.jsx';
import HeroTitle from './components/HeroTitle.jsx';
import Kpis from './components/Kpis.jsx';
import Toasts from './components/Toasts.jsx';
import { api, setToken } from './lib/api.js';
import { doneChecklist, summarize, workloads } from './lib/analyze.js';
import { needsAttention } from './lib/autopilot.js';
import { useRevealAll } from './lib/motion.js';
import { loadBundledSample } from './lib/sample.js';

const TABS = ['Results', 'Interconnect', 'Definition of done', 'Report', 'Autopilot', 'Readiness', 'Runs', 'Plan'];
const SERVER_ONLY = ['Autopilot', 'Readiness', 'Runs'];
const SLUGS = { results: 'Results', interconnect: 'Interconnect', done: 'Definition of done', report: 'Report', autopilot: 'Autopilot', readiness: 'Readiness', runs: 'Runs', plan: 'Plan' };
const IDLE = { state: 'idle', stages: [], message: '' };

// `initial` lets tests render the app with data and without fetching.
export default function App({ initial }) {
  // `?sample` in the URL opens the bundled CPU/gloo sample directly (handy for demos and screenshots)
  const wantSample = !initial && typeof window !== 'undefined' && new URLSearchParams(window.location.search).has('sample');
  const urlTab = typeof window !== 'undefined' ? SLUGS[new URLSearchParams(window.location.search).get('tab')] : undefined;
  const start = initial || (wantSample ? loadBundledSample() : null);
  const [rows, setRows] = useState(start?.rows || []);
  const [comm, setComm] = useState(start?.comm || []);
  const [theme, setTheme] = useState(() => { try { return localStorage.getItem('mgpu-theme') || 'auto'; } catch { return 'auto'; } });
  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'auto') root.removeAttribute('data-theme'); else root.setAttribute('data-theme', theme);
    try { localStorage.setItem('mgpu-theme', theme); } catch { /* storage unavailable */ }
  }, [theme]);
  const [tab, setTab] = useState(() => urlTab || initial?.tab || 'Results');
  const [wl, setWl] = useState('');
  const [server, setServer] = useState(initial ? { state: 'offline' } : { state: 'checking' });
  const [caps, setCaps] = useState(null);
  const [tokenInput, setTokenInput] = useState('');
  const [ap, setAp] = useState(IDLE);
  const [toasts, setToasts] = useState([]);
  useRevealAll();

  const notify = useCallback((msg, kind = 'info') => {
    const id = Math.random().toString(36).slice(2);
    setToasts((t) => [...t.slice(-3), { id, msg, kind }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 5200);
  }, []);

  // mode: 'manual' (replace + toast), 'auto' (only fill an empty dashboard), 'live' (replace silently while a run is producing results)
  const fromServer = useCallback(async (mode = 'manual') => {
    try {
      const r = await api.records();
      if (mode === 'auto') { setRows((p) => (p.length ? p : r.bench)); setComm((p) => (p.length ? p : r.comm)); return; }
      if (mode === 'live' && !r.bench.length && !r.comm.length) return;
      setRows(r.bench); setComm(r.comm);
      if (mode === 'manual') notify(`Loaded ${r.bench.length} benchmark and ${r.comm.length} microbenchmark records from the server`, r.bench.length ? 'ok' : 'warn');
    } catch (e) { if (mode === 'manual') notify(e.message, 'bad'); }
  }, [notify]);

  const connect = useCallback(async () => {
    try {
      await api.health();
      setServer({ state: 'online' });
      setCaps(await api.capabilities());
      fromServer('auto'); // no click needed: whatever the machine already measured appears
    } catch (e) {
      setServer({ state: e.status === 401 ? 'locked' : 'offline' });
    }
  }, [fromServer]);
  useEffect(() => { if (!initial) connect(); }, [initial, connect]);

  // follow the autopilot: fast while it runs, slow otherwise
  const refreshAp = useCallback(async () => { try { setAp(await api.autopilotStatus()); } catch { /* server gone or locked */ } }, []);
  useEffect(() => {
    if (server.state !== 'online') return undefined;
    refreshAp();
    const t = setInterval(refreshAp, ap.state === 'running' ? 1500 : 5000);
    return () => clearInterval(t);
  }, [server.state, ap.state, refreshAp]);
  const prevAp = useRef(null);
  useEffect(() => {
    const p = prevAp.current;
    prevAp.current = ap.state;
    if (p === 'running' && ap.state !== 'running') {
      notify(ap.state === 'done' ? 'Autopilot finished: results are loaded' : `Autopilot ${ap.state}: ${ap.message}`, ap.state === 'done' ? 'ok' : 'bad');
      fromServer('live');
    }
  }, [ap.state, ap.message, notify, fromServer]);
  useEffect(() => { // results appear live while the programme runs
    if (ap.state !== 'running') return undefined;
    const t = setInterval(() => fromServer('live'), 8000);
    return () => clearInterval(t);
  }, [ap.state, fromServer]);
  const autoTabbed = useRef(!!urlTab || !!initial);
  useEffect(() => { // open on the autopilot when it is running or needs attention and nothing else is loaded
    if (autoTabbed.current || server.state !== 'online' || !needsAttention(ap.state)) return;
    autoTabbed.current = true;
    if (!rows.length) setTab('Autopilot');
  }, [ap.state, server.state, rows.length]);

  const wls = useMemo(() => workloads(rows), [rows]);
  const active = wls.find((w) => w.key === wl)?.key || wls[0]?.key || '';
  const rowsW = useMemo(() => rows.filter((r) => `${[r.config.preset, r.config.batch, r.config.seq, r.config.new_tokens, r.config.dtype].join('|')}|${r.label || ''}` === active), [rows, active]);
  const sum = useMemo(() => summarize(rowsW), [rowsW]);
  const done = useMemo(() => doneChecklist(rows, comm), [rows, comm]);
  const tabs = TABS.filter((t) => !SERVER_ONLY.includes(t) || server.state === 'online' || t === tab);
  const needsServer = (what) => <section className="card"><p className="muted">{what} needs the backend (<code>launchers/autopilot.sh</code> or <code>launchers/serve.sh</code>) running on the GPU machine.</p></section>;

  return (
    <div className="app">
      <header>
        <div>
          <span className="label">Project 4 — results dashboard</span>
          <HeroTitle text="Multi-GPU Parallel Inference" />
          <p className="muted sub">Tensor × pipeline parallel inference: scaling, communication, memory and pipeline bubble, checked against the definition of done.</p>
        </div>
        <div className="row">
          <button className="secondary small" onClick={() => setTheme(theme === 'auto' ? 'dark' : theme === 'dark' ? 'light' : 'auto')} title="Theme: auto follows your system">theme: {theme}</button>
          <div className={'server ' + server.state} title="Optional backend (server/app.py)">
            server: {server.state}
            {server.state === 'locked' && (
              <span className="row">
                <input type="password" placeholder="access token" value={tokenInput} onChange={(e) => setTokenInput(e.target.value)} />
                <button onClick={() => { setToken(tokenInput); connect(); }}>Unlock</button>
              </span>
            )}
            {server.state === 'online' && <button className="secondary small" onClick={() => fromServer('manual')}>Load results from server</button>}
          </div>
        </div>
      </header>

      <Loader notify={notify} counts={{ rows: rows.length, comm: comm.length }} onLoad={({ rows: r, comm: c }) => { setRows(r); setComm(c); }} onClear={() => { setRows([]); setComm([]); }} />

      <nav role="tablist">
        {tabs.map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? 'tab on' : 'tab'} onClick={() => setTab(t)}>
            {t}{t === 'Autopilot' && ap.state === 'running' && <i className="live-dot" aria-label="running" />}
          </button>
        ))}
      </nav>

      <div key={tab} className="pane">
        {tab === 'Results' && (
          <>
            {rows.length > 0 && <Kpis rows={rows} comm={comm} done={done} />}
            <EnvPanel rows={rows} />
            {wls.length > 1 && (
              <label className="card row wl">Workload
                <select value={active} onChange={(e) => setWl(e.target.value)}>{wls.map((w) => <option key={w.key} value={w.key}>{w.text} ({w.n} runs)</option>)}</select>
              </label>
            )}
            {!rows.length && <section className="card"><p className="muted">No results loaded yet. On a GPU machine the autopilot produces them by itself; otherwise load <code>raw.jsonl</code>, use the bundled CPU/gloo sample, or connect the backend.</p></section>}
            <SummaryTable sum={sum} />
            {rows.length > 0 && <Charts sum={sum} rows={rowsW} />}
            <Stages rows={rowsW} />
          </>
        )}
        {tab === 'Interconnect' && <CommCharts comm={comm} />}
        {tab === 'Definition of done' && <Checklist items={done} />}
        {tab === 'Report' && <Report rows={rows} comm={comm} />}
        {tab === 'Autopilot' && (server.state === 'online' && caps ? <Autopilot caps={caps} ap={ap} refresh={refreshAp} notify={notify} go={setTab} /> : needsServer('The autopilot'))}
        {tab === 'Readiness' && (server.state === 'online' ? <Readiness onGoRuns={() => setTab('Runs')} caps={caps} /> : needsServer('The readiness check'))}
        {tab === 'Runs' && (server.state === 'online' && caps ? <Runs caps={caps} onFinished={() => fromServer('live')} /> : needsServer('Starting runs'))}
        {tab === 'Plan' && <WeekTracker />}
      </div>
      <footer className="muted small">Nothing on this page is invented: charts and tables show only the records you load. Environment and topology come from the records themselves.</footer>
      <Toasts items={toasts} />
    </div>
  );
}
