// Renders the whole app to HTML with the bundled REAL CPU/gloo sample and checks that key content is present and no
// runtime error is thrown. (Charts need a browser layout, so they render as containers only in SSR.)
import { createServer } from 'vite';
import fs from 'node:fs';
import assert from 'node:assert/strict';
import React from 'react';
import { renderToString } from 'react-dom/server';

const read = (p) => fs.readFileSync(new URL(p, import.meta.url), 'utf8').split('\n').filter((l) => l.trim()).map((l) => JSON.parse(l));
const rows = read('../src/data/sample/raw.jsonl');
const comm = read('../src/data/sample/comm.jsonl');

const server = await createServer({ server: { middlewareMode: true }, appType: 'custom', logLevel: 'error' });
try {
  const { default: App } = await server.ssrLoadModule('/src/App.jsx');
  const html = renderToString(React.createElement(App, { initial: { rows, comm } }));
  assert.match(html, /Multi-GPU Parallel Inference/);
  assert.match(html, /No GPU data loaded/, 'CPU-only data must trigger the warning banner');
  assert.match(html, /TP2×PP2/, 'summary table must list the TP×PP configuration');
  assert.match(html, /single-GPU HF/, 'baseline row expected');
  assert.match(html, /Throughput scaling/);
  console.log(`ssr smoke ok: ${rows.length} bench + ${comm.length} comm records, ${html.length} bytes of HTML`);

  const empty = renderToString(React.createElement(App, { initial: { rows: [], comm: [] } }));
  assert.match(empty, /No results loaded yet/);
  console.log('empty-state render ok');

  // per-stage metrics + pipeline timeline are rendered from the sample's own records
  assert.match(html, /Per-stage metrics and pipeline timeline/);
  assert.match(html, /aria-label="Pipeline timeline: \d+ stages/);
  console.log('per-stage + timeline render ok');
  // report tab: facts + CPU-only draft banner, no invented analysis
  const rep = renderToString(React.createElement(App, { initial: { rows, comm, tab: 'Report' } }));
  assert.match(rep, /DRAFT: no GPU results/);
  assert.match(rep, /Technical report/);
  const done = renderToString(React.createElement(App, { initial: { rows, comm, tab: 'Definition of done' } }));
  assert.match(done, /<strong>0(<!-- -->)? of (<!-- -->)?11<\/strong>/, 'no GPU evidence from CPU data');
  console.log('report + checklist render ok');
} finally {
  await server.close();
}
