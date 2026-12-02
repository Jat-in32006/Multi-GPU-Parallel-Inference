import React from 'react';

const ms = (s) => `${(s * 1000).toFixed(s * 1000 < 10 ? 2 : 1)} ms`;

// Gantt chart of one measured pipeline pass: one row per stage, one bar per micro-batch (darker = later micro-batch).
// Empty space in a row is idle time (the bubble, plus waiting on point-to-point transfers and stage imbalance).
export default function PipelineTimeline({ tl }) {
  const W = 900, left = 78, right = 16, rowH = 40, top = 14, bottom = 38;
  const H = top + tl.n_stages * rowH + bottom;
  const x = (t) => left + (t / tl.wall_s) * (W - left - right);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * tl.wall_s);
  const m = Math.max(tl.n_micro - 1, 1);
  return (
    <svg className="timeline" viewBox={`0 0 ${W} ${H}`} role="img"
      aria-label={`Pipeline timeline: ${tl.n_stages} stages, ${tl.n_micro} micro-batches, pass length ${ms(tl.wall_s)}`}>
      {Array.from({ length: tl.n_stages }, (_, s) => (
        <g key={s}>
          <text x={left - 10} y={top + s * rowH + rowH / 2 + 4} textAnchor="end" className="tl-label">stage {s}</text>
          <rect x={left} y={top + s * rowH + 4} width={W - left - right} height={rowH - 8} rx="4" className="tl-track" />
        </g>
      ))}
      {tl.intervals.map((iv) => {
        const w = Math.max(x(iv.end) - x(iv.start), 1.5);
        return (
          <g key={`${iv.stage}-${iv.mb}`}>
            <rect x={x(iv.start)} y={top + iv.stage * rowH + 4} width={w} height={rowH - 8} rx="4" className="tl-bar" style={{ fillOpacity: 0.3 + 0.7 * (iv.mb / m), '--d': Math.round(150 + (iv.start / tl.wall_s) * 700) }}>
              <title>{`stage ${iv.stage}, micro-batch ${iv.mb}: ${ms(iv.start)} → ${ms(iv.end)} (${ms(iv.end - iv.start)})`}</title>
            </rect>
            {w > 16 && <text x={x(iv.start) + w / 2} y={top + iv.stage * rowH + rowH / 2 + 4} textAnchor="middle" className="tl-mb">{iv.mb}</text>}
          </g>
        );
      })}
      <line x1={left} x2={W - right} y1={top + tl.n_stages * rowH + 4} y2={top + tl.n_stages * rowH + 4} className="tl-axis" />
      {ticks.map((t, i) => (
        <g key={i}>
          <line x1={x(t)} x2={x(t)} y1={top + tl.n_stages * rowH + 4} y2={top + tl.n_stages * rowH + 9} className="tl-axis" />
          <text x={x(t)} y={top + tl.n_stages * rowH + 24} textAnchor={i === 0 ? 'start' : i === 4 ? 'end' : 'middle'} className="tl-label">{ms(t)}</text>
        </g>
      ))}
    </svg>
  );
}
