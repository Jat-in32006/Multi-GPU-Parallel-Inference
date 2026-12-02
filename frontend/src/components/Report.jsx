import React, { useEffect, useMemo, useState } from 'react';
import { buildReport, NOTE_FIELDS } from '../lib/report.js';

export default function Report({ rows, comm }) {
  const [notes, setNotes] = useState(() => { try { return JSON.parse(localStorage.getItem('mgpu-report-notes') || '{}'); } catch { return {}; } });
  useEffect(() => { try { localStorage.setItem('mgpu-report-notes', JSON.stringify(notes)); } catch { /* storage unavailable */ } }, [notes]);
  const md = useMemo(() => buildReport({ rows, comm, notes, date: new Date().toISOString().slice(0, 10) }), [rows, comm, notes]);

  function download() {
    const url = URL.createObjectURL(new Blob([md], { type: 'text/markdown' }));
    const a = document.createElement('a');
    a.href = url; a.download = 'technical_report.md'; a.click(); URL.revokeObjectURL(url);
  }

  return (
    <>
      <section className="card no-print">
        <span className="label">Deliverable — week 10</span>
        <h2>Technical report</h2>
        <p className="muted">
          Facts (setup, tables, interconnect, definition of done) are filled in from the loaded data. The analysis is yours: write it below from the real numbers.
          Nothing is generated for the analysis, so no conclusion can appear that you did not write. Notes are kept in this browser.
        </p>
        <div className="notes">
          {NOTE_FIELDS.map(([k, label]) => (
            <label key={k}>{label}
              <textarea rows={4} value={notes[k] || ''} onChange={(e) => setNotes({ ...notes, [k]: e.target.value })} />
            </label>
          ))}
        </div>
        <div className="row">
          <button onClick={download}>Download Markdown</button>
          <button className="secondary" onClick={() => window.print()}>Print / save as PDF</button>
        </div>
      </section>
      <section className="card report-print">
        <span className="label no-print">Preview</span>
        <pre className="md">{md}</pre>
      </section>
    </>
  );
}
