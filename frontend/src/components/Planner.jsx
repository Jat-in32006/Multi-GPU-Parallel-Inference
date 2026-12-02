import React, { useEffect, useState } from 'react';
import { api } from '../lib/api.js';

const g = (v) => (v == null ? '—' : v.toFixed(2));

// "Will it fit?": weights + KV cache per GPU for a model at a TP x PP. Exact for weights/KV (checked against the real modules in
// tests/test_plan.py); activations, CUDA context and NCCL buffers are NOT counted: they are covered by an explicit headroom assumption.
export default function Planner({ modelPath, gpus, caps }) {
  const detected = gpus && gpus.length ? Math.round(gpus[0].mem_total_mib / 1024) : null;
  const [f, setF] = useState({ arch: 'llama', preset: 'llama-8b', tp: 2, pp: 1, batch: 16, seq: 512, new_tokens: 32, dtype: 'fp16', gpu_mem_gib: 16, headroom: 20, max_gpus: 4 });
  const [res, setRes] = useState(null);
  const [err, setErr] = useState('');
  const set = (k, v) => setF((x) => ({ ...x, [k]: v }));
  useEffect(() => { if (detected) setF((x) => ({ ...x, gpu_mem_gib: detected })); }, [detected]);

  useEffect(() => {
    const t = setTimeout(async () => {
      try {
        setErr('');
        setRes(await api.plan({ arch: modelPath ? 'llama' : f.arch, preset: modelPath ? undefined : f.preset, model_path: modelPath || undefined, tp: f.tp, pp: f.pp,
          batch: f.batch, seq: f.seq, new_tokens: f.new_tokens, dtype: f.dtype, gpu_mem_gib: f.gpu_mem_gib, headroom: f.headroom / 100, max_gpus: f.max_gpus }));
      } catch (e) { setErr(e.message); setRes(null); }
    }, 300);
    return () => clearTimeout(t);
  }, [f, modelPath]);

  const n = (k, min, max, step = 1) => <input type="number" min={min} max={max} step={step} value={f[k]} onChange={(e) => set(k, +e.target.value)} />;
  const presets = caps?.presets?.[f.arch] || ['llama-1b', 'llama-3b', 'llama-8b'];
  const p = res?.plan;
  return (
    <section className="card">
      <span className="label">Before spending GPU hours</span>
      <h2>Will it fit? <span className="muted">(memory planner)</span></h2>
      <div className="formgrid">
        <label>Architecture<select value={f.arch} disabled={!!modelPath} onChange={(e) => { set('arch', e.target.value); set('preset', (caps?.presets?.[e.target.value] || [])[0]); }}>{['llama', 'gpt'].map((a) => <option key={a}>{a}</option>)}</select></label>
        <label>Preset{modelPath ? ' (using the model path above)' : ''}<select value={f.preset} disabled={!!modelPath} onChange={(e) => set('preset', e.target.value)}>{presets.map((x) => <option key={x}>{x}</option>)}</select></label>
        <label>TP{n('tp', 1, 8)}</label><label>PP{n('pp', 1, 8)}</label>
        <label>Batch{n('batch', 1, 256)}</label><label>Seq{n('seq', 1, 8192)}</label>
        <label>New tokens{n('new_tokens', 0, 256)}</label>
        <label>dtype<select value={f.dtype} onChange={(e) => set('dtype', e.target.value)}>{['fp16', 'bf16', 'fp32'].map((d) => <option key={d}>{d}</option>)}</select></label>
        <label>GPU memory (GiB){detected ? ' — detected' : ''}{n('gpu_mem_gib', 1, 1024)}</label>
        <label>Headroom % (assumption){n('headroom', 0, 89)}</label>
        <label>List options up to N GPUs{n('max_gpus', 1, 8)}</label>
      </div>
      {err && <p className="status error" role="alert">{err}</p>}
      {p && !p.valid && <div className="banner warn" role="alert">{p.problems.join('; ')}</div>}
      {p && p.valid && (
        <>
          <div className={'banner ' + (p.fits ? 'ok' : 'warn')} role="status">
            <strong>{res.model.name}</strong> (~{(res.model.params / 1e9).toFixed(2)}B parameters) at TP{p.tp}×PP{p.pp}: up to <strong>{g(p.max_gpu_total_gib)} GiB per GPU</strong>
            {' '}→ {p.fits ? <strong>fits</strong> : <strong>does not fit</strong>} in {f.gpu_mem_gib} GiB with {f.headroom}% headroom.
            {p.pp * p.tp > 1 && plan1(res) === false && <> A single GPU would not hold it, so splitting is necessary (the project's premise).</>}
          </div>
          <div className="scroll"><table className="nums"><thead><tr><th>Stage</th><th>Layers</th><th>Weights (GiB)</th><th>KV cache (GiB)</th><th>Total (GiB)</th><th>Fits</th></tr></thead>
            <tbody>{p.stages.map((s) => <tr key={s.stage}><td>stage {s.stage}</td><td>{s.layers}</td><td>{g(s.weights_gib)}</td><td>{g(s.kv_gib)}</td><td>{g(s.total_gib)}</td><td><span className={'pill ' + (s.fits ? 'ok' : 'fail')}>{s.fits ? 'yes' : 'no'}</span></td></tr>)}</tbody></table></div>
        </>
      )}
      {res && res.options.length > 0 && (
        <>
          <h3>Every TP × PP up to {f.max_gpus} GPUs <span className="muted small">(least memory per GPU first)</span></h3>
          <div className="scroll"><table className="nums"><thead><tr><th>Config</th><th>GPUs</th><th>Max per GPU (GiB)</th><th>Fits in {f.gpu_mem_gib} GiB</th></tr></thead>
            <tbody>{res.options.map((o) => <tr key={`${o.tp}-${o.pp}`}><td>TP{o.tp}×PP{o.pp}</td><td>{o.valid ? o.gpus : o.tp * o.pp}</td><td>{o.valid ? g(o.max_gpu_total_gib) : '—'}</td>
              <td>{o.valid ? <span className={'pill ' + (o.fits ? 'ok' : 'fail')}>{o.fits ? 'yes' : 'no'}</span> : <span className="muted small">invalid: {o.problems[0]}</span>}</td></tr>)}</tbody></table></div>
        </>
      )}
      <p className="muted small">Exact: weights and KV cache (checked against the real model code). Not counted: activations, CUDA context, NCCL buffers, fragmentation: covered only by the headroom you choose. Adjust it after your first real run shows the true peak.</p>
    </section>
  );
}
function plan1(res) { const o = res.options.find((x) => x.valid && x.tp === 1 && x.pp === 1); return o ? o.fits : undefined; }
