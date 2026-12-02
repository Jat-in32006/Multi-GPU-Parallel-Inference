import React from 'react';

const ICON = { met: '✓', cpu: '~', missing: '✗', manual: '?' };
const TEXT = { met: 'GPU data', cpu: 'CPU-only data', missing: 'missing', manual: 'manual check' };

export default function Checklist({ items }) {
  const met = items.filter((i) => i.state === 'met').length;
  const cpu = items.filter((i) => i.state === 'cpu').length;
  return (
    <section className="card">
      <h2>Definition of done (PDF p.11) — derived from the loaded data</h2>
      <p className="muted small">
        <strong>{met} of {items.length}</strong> items are evidenced by real-GPU records.
        {cpu > 0 && <> {cpu} more exist only as CPU/gloo records (they show the tooling works, not performance).</>}
        {' '}“Manual” items cannot be derived from benchmark data.
      </p>
      <ul className="check">
        {items.map((i) => (
          <li key={i.id} className={i.state}>
            <span className="icon" aria-hidden="true">{ICON[i.state]}</span>
            <span><strong>{i.label}</strong> <em className="tag">{TEXT[i.state]}</em>{i.detail ? <span className="muted"> — {i.detail}</span> : null}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
