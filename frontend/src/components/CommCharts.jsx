import React from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

import LazyMount from './LazyMount.jsx';
import { COLORS, axisLabel, axisProps, gridProps, tooltipProps, legendProps } from '../lib/chartTheme.js';
const fmtBytes = (b) => (b >= 1048576 ? `${(b / 1048576).toFixed(0)} MB` : `${(b / 1024).toFixed(0)} KB`);

function Heatmap({ rec }) {
  const n = rec.world;
  const vals = Object.values(rec.p2p_GBps || {});
  if (n < 2 || !vals.length) return null;
  const max = Math.max(...vals);
  return (
    <div>
      <h3>p2p bandwidth (GB/s) — {rec.label || 'run'}, {n} ranks, {fmtBytes(rec.p2p_bytes)} messages</h3>
      <div className="heat" style={{ gridTemplateColumns: `auto repeat(${n}, 1fr)` }}>
        <div />
        {Array.from({ length: n }, (_, j) => <div key={'h' + j} className="hcell head">dst {j}</div>)}
        {Array.from({ length: n }, (_, i) => (
          <React.Fragment key={i}>
            <div className="hcell head">src {i}</div>
            {Array.from({ length: n }, (_, j) => {
              const v = rec.p2p_GBps[`${i}->${j}`];
              return (
                <div key={j} className="hcell" style={{ background: v == null ? 'transparent' : `rgba(255,62,62,${0.1 + 0.8 * (v / max)})` }}>
                  {v == null ? '—' : v.toFixed(1)}
                </div>
              );
            })}
          </React.Fragment>
        ))}
      </div>
      <p className="muted small">This dataset measures T4 PCIe/PHB only; it contains no NVLink measurements. Any NVLink figure in the analysis is a labelled projection, not a measurement.</p>
    </div>
  );
}

export default function CommCharts({ comm }) {
  if (!comm.length) {
    return (
      <section className="card">
        <h2>Interconnect microbenchmark</h2>
        <p className="muted">No <code>comm.jsonl</code> loaded. Run <code>bench/comm_microbench.py</code> (see docs/runbook.md) and load its output.</p>
      </section>
    );
  }
  const sizes = [...new Set(comm.flatMap((r) => r.allreduce.map((a) => a.bytes)))].sort((a, b) => a - b);
  const table = (field) => sizes.map((b) => {
    const row = { bytes: b };
    comm.forEach((r, i) => {
      const a = r.allreduce.find((x) => x.bytes === b);
      if (a) row[`${r.label || 'run'} #${i}`] = field === 'latency_s' ? a.latency_s * 1e6 : a[field];
    });
    return row;
  });
  const keys = comm.map((r, i) => `${r.label || 'run'} #${i}`);
  const chart = (data, unit, title) => (
    <div>
      <h3>{title}</h3>
      <LazyMount height={280}><ResponsiveContainer width="100%" height={280}>
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
          <CartesianGrid {...gridProps} />
          <XAxis {...axisProps} dataKey="bytes" scale="log" type="number" domain={['dataMin', 'dataMax']} tickFormatter={fmtBytes} />
          <YAxis {...axisProps} scale="log" domain={['auto', 'auto']} allowDataOverflow label={axisLabel(unit, { angle: -90, position: 'insideLeft' })} />
          <Tooltip {...tooltipProps} labelFormatter={fmtBytes} formatter={(v) => v.toFixed(3)} />
          <Legend {...legendProps} />
          {keys.map((k, i) => <Line key={k} dataKey={k} stroke={COLORS[i % COLORS.length]} dot connectNulls animationDuration={1000} animationEasing="ease-out" />)}
        </LineChart>
      </ResponsiveContainer></LazyMount>
    </div>
  );
  return (
    <section className="card">
      <h2>Interconnect microbenchmark <span className="muted">(supports the NVLink vs PCIe analysis)</span></h2>
      <p className="muted small">
        Tensor parallelism sends activation-sized all-reduces twice per layer, so small-message <em>latency</em> decides whether TP is viable;
        pipeline parallelism sends one activation per micro-batch per stage boundary, so point-to-point <em>bandwidth</em> matters.
        Backends here: {[...new Set(comm.map((r) => r.backend))].join(', ')}.
      </p>
      {comm.some((r) => r.backend !== 'nccl') && (
        <div className="banner warn" role="alert">
          <strong>Not a GPU interconnect measurement.</strong> At least one run used the <code>{[...new Set(comm.filter((r) => r.backend !== 'nccl').map((r) => r.backend))].join(', ')}</code> backend
          (CPU). Only runs over NCCL on GPUs say anything about NVLink or PCIe.
        </div>
      )}
      <div className="two">
        {chart(table('busbw_GBps'), 'GB/s', 'All-reduce bus bandwidth')}
        {chart(table('latency_s'), 'µs', 'All-reduce latency')}
      </div>
      <div className="heats">{comm.map((r, i) => <Heatmap key={i} rec={r} />)}</div>
    </section>
  );
}
