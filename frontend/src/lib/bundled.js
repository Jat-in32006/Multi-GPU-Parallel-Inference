// Real saved results bundled at build time by scripts/bundle_results.py, so the hosted dashboard shows
// data without a backend. Imported as text so it works from any path (including file://).
import kaggleRaw from '../data/results/kaggle_raw.jsonl?raw';
import kaggleComm from '../data/results/kaggle_comm.jsonl?raw';
import labRaw from '../data/results/lab_raw.jsonl?raw';
import labComm from '../data/results/lab_comm.jsonl?raw';
import { parseJsonl, isBench, isComm } from './analyze.js';

const SOURCES = {
  kaggle: { raw: kaggleRaw, comm: kaggleComm },
  nvidia_lab: { raw: labRaw, comm: labComm },
};

const cache = {};

export function loadBundledResults(source = 'kaggle') {
  const id = SOURCES[source] ? source : 'kaggle';
  if (!cache[id]) {
    const s = SOURCES[id];
    cache[id] = {
      rows: parseJsonl(s.raw).records.filter(isBench),
      comm: parseJsonl(s.comm).records.filter(isComm),
    };
  }
  return cache[id];
}

export function bundledCounts() {
  const out = {};
  for (const id of Object.keys(SOURCES)) {
    const d = loadBundledResults(id);
    out[id] = { bench: d.rows.length, comm: d.comm.length };
  }
  return out;
}
