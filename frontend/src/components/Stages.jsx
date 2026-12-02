import React, { useState } from 'react';
import PipelineTimeline from './PipelineTimeline.jsx';
import { perStageOf, recordsWithTimeline, sysName, timelineOf } from '../lib/analyze.js';

const f = (v, d = 2) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d));

export default function Stages({ rows }) {
  const recs = recordsWithTimeline(rows);
  // default to the configuration with the most micro-batches: it shows the pipeline filling and draining best
  const best = recs.reduce((b, x, k) => (x.config.micro_batches > recs[b].config.micro_batches ? k : b), 0);
  const [pick, setPick] = useState(null);
  if (!recs.length) return null;
  const i = pick ?? best;
  const r = recs[Math.min(i, recs.length - 1)];
  const stages = perStageOf(r);
  const tl = timelineOf(r);
  const m = r.metrics;
  return (
    <section className="card">
      <span className="label">03 — Per stage</span>
      <h2>Per-stage metrics and pipeline timeline <span className="muted">(PDF §2: metrics collected per stage)</span></h2>
      {recs.length > 1 && (
        <label className="row wl">Configuration
          <select value={i} onChange={(e) => setPick(+e.target.value)}>
            {recs.map((x, k) => <option key={k} value={k}>{sysName(x)} · {x.config.mode}</option>)}
          </select>
        </label>
      )}
      <div className="scroll">
        <table className="nums">
          <thead><tr><th>Stage</th><th>TP ranks</th><th>Layers</th><th>Weights/GPU (GB)</th><th>Peak mem/GPU (GB)</th><th>Comm. fraction</th><th>Idle fraction</th></tr></thead>
          <tbody>
            {stages.map((s) => (
              <tr key={s.stage}><td>stage {s.stage}</td><td>{s.ranks}</td><td>{s.layers ?? '—'}</td><td>{f(s.weightGB, 3)}</td><td>{f(s.peakGB, 2)}</td><td>{f(s.comm)}</td><td>{f(s.idle)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <h3>Pipeline timeline <span className="muted small">({tl.step}, {tl.n_stages} stages × {tl.n_micro} micro-batches)</span></h3>
      <PipelineTimeline tl={tl} />
      <p className="status">
        idle fraction — measured per rank: {f(m.bubble_measured_idle_frac)} · from this timeline: {f(tl.idleFromTimeline)} · theoretical (p−1)/(m+p−1): {f(tl.theory)}
      </p>
      <p className="muted small">
        Bars are one micro-batch's compute on tensor-parallel rank 0 of each stage; empty space is idle: the pipeline bubble plus time waiting for the previous stage,
        point-to-point transfers and stage imbalance, so measured idle exceeds the theoretical bubble. Stages are aligned on the machine-wide monotonic clock
        (single machine), so a stage never appears to start a micro-batch before the previous stage finished it.
      </p>
    </section>
  );
}
