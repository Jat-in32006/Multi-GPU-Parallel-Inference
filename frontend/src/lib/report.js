// Builds a Markdown technical report from LOADED data plus the author's own notes. It states facts from the records and
// never writes the analysis itself: that stays in `notes`, so no conclusion can appear that the author did not write.
import { summarize, workloads, doneChecklist, hasGpuData, topologyText, fkey } from './analyze.js';

const f = (v, d = 2) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d));
export const NOTE_FIELDS = [
  ['correctness', 'Correctness (equivalence with single-GPU: tolerance, max error, test output)'],
  ['analysis', 'Analysis (which TP/PP combination suits which interconnect, supported by the tables above)'],
  ['conclusions', 'Conclusions'],
  ['limitations', 'Limitations and what was not done'],
];

export function buildReport({ rows, comm, notes = {}, title = 'Multi-GPU Tensor and Pipeline Parallel Inference: technical report', date = null }) {
  const gpu = hasGpuData(rows);
  const L = [`# ${title}`, ''];
  if (date) L.push(`_Generated ${date} from ${rows.length} benchmark and ${comm.length} microbenchmark records._`, '');
  if (!gpu) {
    L.push('> **DRAFT: no GPU results.** Every record loaded here comes from CPU (gloo) runs or lacks GPU information. They show that the code runs; they are not performance results and must not be reported as such.', '');
  }
  const env = (rows.find((r) => r.env && r.env.cuda_available) || rows[0] || {}).env || {};
  L.push('## 1. Setup', '');
  L.push(`- GPUs: ${(env.gpus || []).length ? env.gpus.join(', ') : 'none recorded'}`,
    `- Driver: ${env.nvidia_smi_driver && !String(env.nvidia_smi_driver).startsWith('unavailable') ? env.nvidia_smi_driver : '—'}; CUDA (torch build): ${env.torch_cuda ?? '—'}; NCCL: ${env.nccl ?? '—'}`,
    `- Packages: ${Object.entries(env.packages || {}).map(([k, v]) => `${k} ${v ?? '—'}`).join(', ') || '—'}`,
    `- Python ${env.python ?? '—'}, ${env.platform ?? '—'}`, '');
  const topo = topologyText(rows);
  L.push(topo ? ['- Topology (`nvidia-smi topo -m`):', '', '```', topo, '```'].join('\n') : '- Topology: not recorded', '');
  L.push('## 2. Correctness', '', notes.correctness?.trim() || '_TODO: paste the pytest output (CPU/gloo and GPU/NCCL) and the agreed tolerance._', '');
  L.push('## 3. Results', '');
  if (!rows.length) L.push('_No benchmark records loaded._', '');
  for (const w of workloads(rows)) {
    const sum = summarize(rows.filter((r) => fkey(r) === w.key));
    L.push(`### ${w.text}`, '', '| System | GPUs | tokens/s | Scaling eff. | Latency (s) | TTFT (s) | Comm. fraction | Bubble meas. / theory | Weights/GPU (GB) | Peak mem/GPU (GB) |', '|---|---|---|---|---|---|---|---|---|---|');
    for (const s of sum) {
      L.push(`| ${s.name} | ${s.gpus} | ${f(s.tps, 1)} | ${s.eff == null ? 'n/a' : f(s.eff)} | ${f(s.latency, 4)} | ${f(s.ttft, 4)} | ${f(s.comm)} | ${s.bubble == null ? '—' : `${f(s.bubble)} / ${f(s.bubbleTheory)}`} | ${f(s.weightGB, 3)} | ${f(s.peakGB, 2)} |`);
    }
    L.push('');
  }
  L.push('## 4. Interconnect', '');
  if (!comm.length) L.push('_No microbenchmark loaded._', '');
  for (const c of comm) {
    const big = c.allreduce[c.allreduce.length - 1];
    const small = c.allreduce[0];
    L.push(`- \`${c.label || 'run'}\` (${c.world} ranks, backend ${c.backend}): all-reduce bus bandwidth at ${(big.bytes / 1048576).toFixed(0)} MB = ${f(big.busbw_GBps, 1)} GB/s; smallest-message latency = ${f(small.latency_s * 1e6, 0)} µs` + (c.backend !== 'nccl' ? ' (**not a GPU interconnect measurement**)' : ''));
  }
  L.push('', '## 5. Definition of done (PDF p.11), from the loaded data', '');
  const tag = { met: 'GPU data', cpu: 'CPU-only data', missing: 'MISSING', manual: 'manual check' };
  for (const i of doneChecklist(rows, comm)) L.push(`- [${i.state === 'met' ? 'x' : ' '}] ${i.label}: ${tag[i.state]}${i.detail ? ` — ${i.detail}` : ''}`);
  L.push('', '## 6. Analysis', '', notes.analysis?.trim() || '_TODO: written by the authors from the tables and plots above. State where DeepSpeed/vLLM win; explain measured vs theoretical bubble; near-linear scaling is rarely achieved (PDF §11): report the real numbers._', '');
  L.push('## 7. Conclusions', '', notes.conclusions?.trim() || '_TODO_', '');
  L.push('## 8. Limitations', '', notes.limitations?.trim() || '_TODO: see docs/architecture.md (known limitations) and docs/decisions.md._', '');
  return L.join('\n');
}
