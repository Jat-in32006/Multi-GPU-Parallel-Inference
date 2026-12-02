import React from 'react';
import { toCsv } from '../lib/analyze.js';

const f = (v, d = 2) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d));

export default function SummaryTable({ sum }) {
  if (!sum.length) return null;
  function download() {
    const url = URL.createObjectURL(new Blob([toCsv(sum)], { type: 'text/csv' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = 'summary.csv';
    a.click();
    URL.revokeObjectURL(url);
  }
  return (
    <section className="card">
      <div className="row between">
        <h2>Summary (best micro-batch setting per configuration)</h2>
        <button className="secondary" onClick={download}>Download CSV</button>
      </div>
      <div className="scroll">
        <table className="nums">
          <thead>
            <tr>
              <th>System</th><th>GPUs</th><th>tokens/s</th><th title="(tokens/s ÷ single-GPU tokens/s) ÷ GPUs; blank if no single-GPU baseline was measured">Scaling eff.</th>
              <th>Latency (s)</th><th>TTFT (s)</th><th>TPOT (s)</th><th>Comm. fraction</th><th>Bubble meas. / theory</th>
              <th>Weights/GPU (GB)</th><th>Peak mem/GPU (GB)</th>
            </tr>
          </thead>
          <tbody>
            {sum.map((s) => (
              <tr key={s.fkey + s.name + s.system}>
                <td>{s.name}</td><td>{s.gpus}</td><td>{f(s.tps, 1)}</td><td>{s.eff == null ? 'n/a' : f(s.eff)}</td>
                <td>{f(s.latency, 4)}</td><td>{f(s.ttft, 4)}</td><td>{f(s.tpot, 4)}</td><td>{f(s.comm)}</td>
                <td>{s.bubble == null ? '—' : `${f(s.bubble)} / ${f(s.bubbleTheory)}`}</td>
                <td>{f(s.weightGB, 3)}</td><td>{f(s.peakGB, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        Bubble “measured” is the mean idle fraction per rank; it also includes point-to-point time and stage imbalance, so it is not a pure bubble.
        TTFT = time to generate 1 token, TPOT = (latency − TTFT)/(new tokens − 1); both only in generation mode.
      </p>
    </section>
  );
}
