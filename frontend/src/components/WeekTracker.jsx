import React from 'react';
import { WEEKS, STATE_TEXT } from '../data/weeks.js';

export default function WeekTracker() {
  return (
    <section className="card">
      <h2>10-week plan: status of the code <span className="muted">(PDF §8)</span></h2>
      <p className="muted small">This tracks the <em>code</em>, not results. Benchmark evidence appears in the other tabs only when real result files are loaded.</p>
      <div className="scroll">
        <table>
          <thead><tr><th>Week</th><th>PDF deliverable</th><th>State</th><th>Where</th><th>Remaining</th></tr></thead>
          <tbody>
            {WEEKS.map((w) => (
              <tr key={w.week}>
                <td>{w.week}</td><td>{w.title}</td>
                <td><span className={'pill ' + w.state}>{STATE_TEXT[w.state]}</span></td>
                <td><code>{w.where}</code></td><td>{w.todo}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
