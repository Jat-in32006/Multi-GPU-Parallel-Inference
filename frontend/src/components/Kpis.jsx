import React from 'react';
import { useCountUp, useInView } from '../lib/motion.js';
import { hasGpuData } from '../lib/analyze.js';

function Kpi({ label, value, suffix = '', text, tone }) {
  const [ref, seen] = useInView();
  const n = useCountUp(value ?? 0, { start: seen });
  return (
    <div ref={ref} className={'kpi' + (tone ? ' ' + tone : '')}>
      <b>{text ?? `${n.toLocaleString()}${suffix}`}</b>
      <span className="label">{label}</span>
    </div>
  );
}

// Facts about what is loaded: nothing here is a performance claim.
export default function Kpis({ rows, comm, done }) {
  const gpu = hasGpuData(rows);
  const met = done.filter((i) => i.state === 'met').length;
  return (
    <div className="kpis" aria-label="Summary of the loaded data">
      <Kpi label="benchmark records" value={rows.length} />
      <Kpi label="systems measured" value={new Set(rows.map((r) => r.system)).size} />
      <Kpi label="most GPUs in one run" value={rows.reduce((m, r) => Math.max(m, r.config.gpus), 0)} />
      <Kpi label="interconnect runs" value={comm.length} />
      <Kpi label="definition of done (GPU evidence)" value={met} suffix={`/${done.length}`} tone={met === done.length ? 'good' : 'bad'} />
      <Kpi label="data source" text={rows.length ? (gpu ? 'GPU' : 'CPU only') : 'none'} tone={gpu ? 'good' : 'bad'} />
    </div>
  );
}
