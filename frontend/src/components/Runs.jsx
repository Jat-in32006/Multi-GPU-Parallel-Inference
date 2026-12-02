import React, { useEffect, useState } from 'react';
import { api } from '../lib/api.js';

const STAGES = [
  ['env', 'record environment + topology'], ['tests', 'pytest (CPU tests, several minutes)'], ['baseline', 'single-GPU baseline'],
  ['sweep', 'TP × PP × micro-batch grid, batch/seq sweeps'], ['comm', 'interconnect microbenchmark'],
  ['libs', 'DeepSpeed + vLLM (needs a model path)'], ['analyze', 'tables, plots, draft report'],
];
const BENCH = { arch: 'gpt', preset: 'tiny', impl: 'parallel', tp: 1, pp: 1, micro_batches: 1, batch: 4, seq: 8, new_tokens: 0, dtype: 'fp32', iters: 3, warmup: 1, pp_scatter: false, label: 'ui', model_path: '' };
const PROG = { gpus: 2, arch: 'llama', preset: 'llama-1b', model_path: '', dtype: 'fp16', batch: 16, seq: 512, new_tokens: 32, skip: ['tests', 'libs'], gpu_sets: '', dry_run: true, out_name: 'programme' };

export default function Runs({ caps, onFinished }) {
  const [form, setForm] = useState(BENCH);
  const [prog, setProg] = useState(PROG);
  const [jobs, setJobs] = useState([]);
  const [err, setErr] = useState('');
  const [open, setOpen] = useState(null);
  const [full, setFull] = useState(false);
  const [log, setLog] = useState('');
  const set = (k, v) => setForm((f) => ({ ...f, [k]: v }));
  const setP = (k, v) => setProg((f) => ({ ...f, [k]: v }));
  const running = jobs.some((j) => j.status === 'running');

  useEffect(() => {
    let stop = false;
    let prevRunning = false;
    async function tick() {
      try {
        const js = await api.jobs();
        if (stop) return;
        setJobs(js);
        const nowRunning = js.some((j) => j.status === 'running');
        if (prevRunning && !nowRunning) onFinished?.();
        prevRunning = nowRunning;
        if (open) setLog((await api.job(open, full ? 200000 : 8000)).log_tail);
      } catch (e) { if (!stop) setErr(e.message); }
    }
    tick();
    const t = setInterval(tick, 2000);
    return () => { stop = true; clearInterval(t); };
  }, [open, full, onFinished]);

  async function submit(e) {
    e.preventDefault(); setErr('');
    const body = { ...form, tp: +form.tp, pp: +form.pp, micro_batches: +form.micro_batches, batch: +form.batch, seq: +form.seq, new_tokens: +form.new_tokens, iters: +form.iters, warmup: +form.warmup };
    if (!body.model_path) delete body.model_path;
    try { setOpen((await api.startJob(body)).id); } catch (e2) { setErr(e2.message); }
  }
  async function startProgramme(dry) {
    setErr('');
    const body = { ...prog, dry_run: dry, gpus: +prog.gpus, batch: +prog.batch, seq: +prog.seq, new_tokens: +prog.new_tokens };
    if (!body.model_path) delete body.model_path;
    if (!body.preset || body.model_path) delete body.preset;
    try { setOpen((await api.startProgramme(body)).id); } catch (e2) { setErr(e2.message); }
  }
  const presets = caps?.presets?.[form.arch] || [];
  const num = (k, min, max) => <input type="number" min={min} max={max} value={form[k]} onChange={(e) => set(k, e.target.value)} />;
  const numP = (k, min, max) => <input type="number" min={min} max={max} value={prog[k]} onChange={(e) => setP(k, e.target.value)} />;
  const toggleStage = (s) => setP('skip', prog.skip.includes(s) ? prog.skip.filter((x) => x !== s) : [...prog.skip, s]);

  return (
    <>
      {caps && !caps.cuda && (
        <div className="banner warn" role="alert">
          The server has <strong>no CUDA GPU</strong>: single benchmarks run on CPU (gloo, max {caps.max_procs} processes) and the full programme can only be previewed. CPU results prove the code works, <strong>not GPU performance</strong>.
        </div>
      )}
      <section className="card">
        <span className="label">Weeks 7–9 — the whole programme</span>
        <h2>Run the experiment programme</h2>
        <p className="muted">Runs <code>bench/run_all.py</code>: baseline, TP × PP × micro-batch grid, sweeps, interconnect microbenchmark, library comparisons, analysis. Results land in <code>results/{prog.out_name}_&lt;time&gt;/</code> and appear in the dashboard.</p>
        <div className="formgrid">
          <label>GPUs to use{numP('gpus', 1, 8)}</label>
          <label>Architecture<select value={prog.arch} onChange={(e) => { setP('arch', e.target.value); setP('preset', e.target.value === 'llama' ? 'llama-1b' : 'large'); }}>{['llama', 'gpt'].map((a) => <option key={a}>{a}</option>)}</select></label>
          <label>Preset (random weights)<select value={prog.preset} onChange={(e) => setP('preset', e.target.value)} disabled={!!prog.model_path}>{(caps?.presets?.[prog.arch] || []).map((p) => <option key={p}>{p}</option>)}</select></label>
          <label>Model path (real weights, llama)<input value={prog.model_path} onChange={(e) => setP('model_path', e.target.value)} placeholder="local HF directory" /></label>
          <label>dtype<select value={prog.dtype} onChange={(e) => setP('dtype', e.target.value)}>{['fp16', 'bf16', 'fp32'].map((d) => <option key={d}>{d}</option>)}</select></label>
          <label>Batch{numP('batch', 1, 256)}</label>
          <label>Seq{numP('seq', 1, 8192)}</label>
          <label>New tokens{numP('new_tokens', 1, 256)}</label>
          <label>GPU sets for link comparison<input value={prog.gpu_sets} onChange={(e) => setP('gpu_sets', e.target.value)} placeholder="0,1;0,2" /></label>
          <label>Output name<input value={prog.out_name} onChange={(e) => setP('out_name', e.target.value)} /></label>
        </div>
        <h3>Stages</h3>
        <div className="stagepick">
          {STAGES.map(([s, d]) => (
            <label key={s} className="check1"><input type="checkbox" checked={!prog.skip.includes(s)} onChange={() => toggleStage(s)} /> <span><strong>{s}</strong> <span className="muted small">{d}</span></span></label>
          ))}
        </div>
        <div className="row">
          <button className="secondary" onClick={() => startProgramme(true)} disabled={running}>Preview commands (dry run)</button>
          <button onClick={() => startProgramme(false)} disabled={running || !caps?.cuda}>{caps?.cuda ? 'Run on GPUs' : 'Needs GPUs'}</button>
          <button className="secondary" onClick={async () => { try { setOpen((await api.startGpuTests()).id); } catch (e) { setErr(e.message); } }} disabled={running}>Run GPU correctness tests</button>
        </div>
      </section>

      <section className="card">
        <span className="label">Single run</span>
        <h2>Run one benchmark</h2>
        <form onSubmit={submit} className="formgrid">
          <label>Architecture<select value={form.arch} onChange={(e) => { set('arch', e.target.value); set('preset', caps.presets[e.target.value][0]); set('impl', 'parallel'); }}>{['gpt', 'llama'].map((a) => <option key={a}>{a}</option>)}</select></label>
          <label>Preset<select value={form.preset} onChange={(e) => set('preset', e.target.value)}>{presets.map((p) => <option key={p}>{p}</option>)}</select></label>
          <label>System<select value={form.impl} onChange={(e) => set('impl', e.target.value)}>
            <option value="parallel">own TP×PP</option>
            {form.arch === 'gpt' && <option value="reference">single-GPU reference</option>}
            {form.arch === 'llama' && <option value="hf">single-GPU Hugging Face</option>}
          </select></label>
          <label>TP{num('tp', 1, 8)}</label>
          <label>PP{num('pp', 1, 8)}</label>
          <label>Micro-batches{num('micro_batches', 1, 64)}</label>
          <label>Batch{num('batch', 1, 256)}</label>
          <label>Seq{num('seq', 1, 8192)}</label>
          <label>New tokens (0 = prefill){num('new_tokens', 0, 256)}</label>
          <label>dtype<select value={form.dtype} onChange={(e) => set('dtype', e.target.value)}>{['fp32', 'fp16', 'bf16'].map((d) => <option key={d}>{d}</option>)}</select></label>
          <label>Iterations{num('iters', 1, 50)}</label>
          <label>Label<input value={form.label} onChange={(e) => set('label', e.target.value)} /></label>
          <label className="check1"><input type="checkbox" checked={form.pp_scatter} onChange={(e) => set('pp_scatter', e.target.checked)} /> PP scatter/gather</label>
          <label>Model path (optional, llama)<input value={form.model_path} onChange={(e) => set('model_path', e.target.value)} placeholder="local HF directory" /></label>
          <div className="row"><button type="submit" disabled={running}>{running ? 'A job is running…' : 'Start run'}</button></div>
        </form>
      </section>

      <section className="card">
        <h2>Jobs</h2>
        {err && <p className="status error" role="alert">{err}</p>}
        {!jobs.length && <p className="muted">No jobs yet.</p>}
        <ul className="jobs">
          {jobs.map((j) => (
            <li key={j.id}>
              <button className="linklike" onClick={() => { setOpen(open === j.id ? null : j.id); setFull(false); }}>{j.id}</button>{' '}
              <span className={'pill ' + j.status}>{j.status}</span> <span className="tag">{j.kind}</span>{' '}
              <span className="muted small">{j.summary}</span>
              {j.status === 'running' && <button className="ghost small" onClick={() => api.cancel(j.id)}>Cancel</button>}
              {open === j.id && (
                <>
                  <pre className="log">{log || '(no output yet)'}</pre>
                  <button className="secondary small" onClick={() => setFull(!full)}>{full ? 'Show last 8 KB' : 'Show full log'}</button>
                </>
              )}
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}
