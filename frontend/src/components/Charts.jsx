import React from 'react';
import { ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, BarChart, Bar } from 'recharts';
import { scalingSeries, bubbleSeries } from '../lib/analyze.js';
import LazyMount from './LazyMount.jsx';
import { seriesColor, axisLabel, axisProps, gridProps, tooltipProps, legendProps } from '../lib/chartTheme.js';

function LineScatter({ series, xLabel, yLabel, yDomain }) {
  if (!series.length) return <p className="muted">No data for this chart in the selected workload.</p>;
  return (
    <LazyMount height={300}><ResponsiveContainer width="100%" height={300}>
      <ScatterChart margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
        <CartesianGrid {...gridProps} />
        <XAxis {...axisProps} type="number" dataKey="x" name={xLabel} allowDecimals={false} domain={['dataMin', 'dataMax']} label={axisLabel(xLabel, { position: 'insideBottom', offset: -12 })} />
        <YAxis {...axisProps} type="number" dataKey="y" name={yLabel} domain={yDomain || [0, 'auto']} label={axisLabel(yLabel, { angle: -90, position: 'insideLeft' })} />
        <Tooltip {...tooltipProps} cursor={{ strokeDasharray: '3 3' }} formatter={(v) => (typeof v === 'number' ? v.toFixed(3) : v)} />
        <Legend {...legendProps} verticalAlign="top" height={30} />
        {series.map((s, i) => {
          const c = seriesColor(s.name, i, s.dashed);
          return <Scatter key={s.name} name={s.name} data={s.points} fill={c} line={{ stroke: c, strokeDasharray: s.dashed ? '5 4' : undefined }} lineType="joint" animationDuration={1000} animationEasing="ease-out" />;
        })}
      </ScatterChart>
    </ResponsiveContainer></LazyMount>
  );
}

export default function Charts({ sum, rows }) {
  const own = sum.filter((s) => s.system === 'own-parallel');
  const bar = (key) => own.filter((s) => s[key] != null).map((s) => ({ name: s.name, value: s[key] }));
  return (
    <>
      <section className="card">
        <span className="label">02 — Scaling</span>
        <h2>Throughput scaling</h2>
        <LineScatter series={scalingSeries(sum, 'tps')} xLabel="GPUs" yLabel="tokens/s" />
      </section>
      <section className="card">
        <h2>Scaling efficiency <span className="muted">(1.0 = linear; PDF §11: near-linear is rarely achieved)</span></h2>
        <LineScatter series={scalingSeries(sum, 'eff')} xLabel="GPUs" yLabel="efficiency" />
        {!sum.some((s) => s.eff != null) && <p className="muted">Efficiency needs a single-GPU baseline for the same workload (not in the loaded data).</p>}
      </section>
      <section className="card two">
        <div>
          <h2>Communication time fraction</h2>
          <LazyMount height={280}><ResponsiveContainer width="100%" height={280}>
            <BarChart data={bar('comm')} margin={{ top: 8, right: 8, bottom: 70, left: 0 }}>
              <CartesianGrid {...gridProps} />
              <XAxis dataKey="name" interval={0} angle={-40} textAnchor="end" height={80} stroke="var(--line)" tick={{ ...axisProps.tick, fontSize: 10 }} />
              <YAxis {...axisProps} domain={[0, 1]} />
              <Tooltip {...tooltipProps} formatter={(v) => v.toFixed(3)} />
              <Bar dataKey="value" name="comm. fraction" fill="var(--accent)" animationDuration={800} animationEasing="ease-out" />
            </BarChart>
          </ResponsiveContainer></LazyMount>
        </div>
        <div>
          <h2>Weight memory per GPU (GB)</h2>
          <LazyMount height={280}><ResponsiveContainer width="100%" height={280}>
            <BarChart data={bar('weightGB')} margin={{ top: 8, right: 8, bottom: 70, left: 0 }}>
              <CartesianGrid {...gridProps} />
              <XAxis dataKey="name" interval={0} angle={-40} textAnchor="end" height={80} stroke="var(--line)" tick={{ ...axisProps.tick, fontSize: 10 }} />
              <YAxis {...axisProps} />
              <Tooltip {...tooltipProps} formatter={(v) => v.toFixed(3)} />
              <Bar dataKey="value" name="GB" fill="var(--ink)" animationDuration={800} animationEasing="ease-out" />
            </BarChart>
          </ResponsiveContainer></LazyMount>
        </div>
      </section>
      <section className="card">
        <h2>Pipeline bubble vs micro-batch count <span className="muted">(measured idle vs theoretical (p−1)/(m+p−1))</span></h2>
        <LineScatter series={bubbleSeries(rows)} xLabel="micro-batches" yLabel="idle fraction" yDomain={[0, 1]} />
      </section>
    </>
  );
}
