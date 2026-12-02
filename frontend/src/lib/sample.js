// Bundled sample: REAL records from CPU/gloo runs of a tiny model (label "cpu-sample"). Imported as text so it works
// offline and from file://. It demonstrates the layout; it is NOT GPU performance and the dashboard says so.
import rawSample from '../data/sample/raw.jsonl?raw';
import commSample from '../data/sample/comm.jsonl?raw';
import { parseJsonl, isBench, isComm } from './analyze.js';

export function loadBundledSample() {
  return {
    rows: parseJsonl(rawSample).records.filter(isBench),
    comm: parseJsonl(commSample).records.filter(isComm),
  };
}
