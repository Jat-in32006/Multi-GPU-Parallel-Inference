// Run: npm test   (fixtures are hand-built to test the ARITHMETIC; they are not measurements)
import test from 'node:test';
import assert from 'node:assert/strict';
import { parseJsonl, summarize, scalingSeries, doneChecklist, hasGpuData, toCsv, bubbleSeries } from '../src/lib/analyze.js';

const rec = (system, tp, pp, tps, label, extra = {}) => ({
  system, label,
  config: { preset: 'm', batch: 8, seq: 16, new_tokens: 0, dtype: 'fp16', tp, pp, gpus: tp * pp, micro_batches: extra.micro ?? 1, pp_scatter: false },
  metrics: { tokens_per_s: tps, latency_s_mean: 1, weight_bytes_per_gpu: Array(tp * pp).fill(2e9), peak_mem_bytes_per_gpu: [], comm_fraction_mean: 0.1,
    bubble_theoretical: pp > 1 ? (pp - 1) / ((extra.micro ?? 1) + pp - 1) : 0, bubble_measured_idle_frac: extra.bubble ?? null },
  env: extra.env ?? {},
});

test('parseJsonl skips blanks and reports bad lines', () => {
  const { records, errors } = parseJsonl('{"a":1}\n\n{bad}\n{"b":2}\n');
  assert.equal(records.length, 2);
  assert.equal(errors.length, 1);
});

test('scaling efficiency matches baseline across labels (same numbers as tests/test_analyze.py)', () => {
  const rows = [rec('hf-single', 1, 1, 100, 'baseline'), rec('own-parallel', 2, 1, 160, 'grid'), rec('own-parallel', 1, 2, 120, 'grid', { micro: 4 })];
  const s = summarize(rows);
  const tp2 = s.find((x) => x.name === 'TP2×PP1');
  const pp2 = s.find((x) => x.name.startsWith('TP1×PP2'));
  assert.ok(Math.abs(tp2.eff - 0.8) < 1e-12);
  assert.ok(Math.abs(pp2.eff - 0.6) < 1e-12);
});

test('best micro-batch setting is kept per config; no baseline => eff is null (not invented)', () => {
  const rows = [rec('own-parallel', 1, 2, 90, 'g', { micro: 2 }), rec('own-parallel', 1, 2, 120, 'g', { micro: 4 })];
  const s = summarize(rows);
  assert.equal(s.length, 1);
  assert.equal(s[0].tps, 120);
  assert.equal(s[0].eff, null);
});

test('scaling series include an ideal-linear line only when a baseline exists', () => {
  const withBase = scalingSeries(summarize([rec('hf-single', 1, 1, 100, 'b'), rec('own-parallel', 2, 1, 160, 'b')]), 'tps');
  assert.ok(withBase.find((s) => s.name === 'ideal (linear)'));
  const noBase = scalingSeries(summarize([rec('own-parallel', 2, 1, 160, 'b')]), 'tps');
  assert.ok(!noBase.find((s) => s.name === 'ideal (linear)'));
});

test('checklist: nothing is marked met without data; GPU flag follows the environment', () => {
  const empty = doneChecklist([], []);
  assert.ok(empty.filter((i) => i.state === 'met').length === 0);
  assert.equal(empty.find((i) => i.id === 'match').state, 'manual');
  const cpu = [rec('own-parallel', 2, 1, 5, 'x', { env: { cuda_available: false, gpu_count: 0 } })];
  assert.equal(hasGpuData(cpu), false);
  assert.equal(doneChecklist(cpu, []).find((i) => i.id === 'gpu').state, 'missing');
  const gpu = [rec('own-parallel', 2, 1, 5, 'x', { env: { cuda_available: true, gpu_count: 2 } })];
  assert.equal(hasGpuData(gpu), true);
});

test('bubble series pairs measured with theory; csv escapes', () => {
  const rows = [rec('own-parallel', 1, 2, 10, 'x', { micro: 2, bubble: 0.4 }), rec('own-parallel', 1, 2, 12, 'x', { micro: 4, bubble: 0.3 })];
  const b = bubbleSeries(rows);
  assert.equal(b.length, 2);
  assert.ok(Math.abs(b[1].points[0].y - 1 / 3) < 1e-12); // theory (p-1)/(m+p-1), p=2, m=2
  assert.ok(toCsv(summarize(rows)).split('\n').length >= 2);
});

test('checklist: performance items are only "met" with GPU data; CPU-only data is reported as cpu', () => {
  const mkRows = (env) => [rec('hf-single', 1, 1, 100, 'b', { env }), rec('own-parallel', 2, 1, 160, 'b', { env }),
    rec('own-parallel', 1, 2, 120, 'b', { micro: 2, bubble: 0.3, env })];
  const cpu = doneChecklist(mkRows({ cuda_available: false, gpu_count: 0 }), []);
  assert.equal(cpu.filter((i) => i.state === 'met').length, 0, 'no item may be met from CPU-only data');
  for (const id of ['baseline', 'tp', 'pp', 'bubble', 'mem']) assert.equal(cpu.find((i) => i.id === id).state, 'cpu', id);
  assert.equal(cpu.find((i) => i.id === 'tppp').state, 'missing');
  const gpu = doneChecklist(mkRows({ cuda_available: true, gpu_count: 2 }), []);
  for (const id of ['gpu', 'baseline', 'tp', 'pp', 'bubble', 'mem']) assert.equal(gpu.find((i) => i.id === id).state, 'met', id);
  assert.equal(gpu.find((i) => i.id === 'lib').state, 'missing');
});

import { perStageOf, timelineOf, recordsWithTimeline, tpGroupLinks } from '../src/lib/analyze.js';
import { buildReport } from '../src/lib/report.js';

const withStages = (extra = {}) => {
  const r = rec('own-parallel', 2, 2, 50, 'x', { micro: 2, bubble: 0.3, env: extra.env ?? {} });
  r.metrics.per_rank = [
    { rank: 0, pp_rank: 0, tp_rank: 0, layers: 2, weight_bytes: 4e9, peak_bytes: 6e9, comm_frac: 0.2, idle_frac: 0.3 },
    { rank: 1, pp_rank: 0, tp_rank: 1, layers: 2, weight_bytes: 4e9, peak_bytes: 5e9, comm_frac: 0.4, idle_frac: 0.5 },
    { rank: 2, pp_rank: 1, tp_rank: 0, layers: 2, weight_bytes: 3e9, peak_bytes: null, comm_frac: 0.1, idle_frac: null },
    { rank: 3, pp_rank: 1, tp_rank: 1, layers: 2, weight_bytes: 3e9, peak_bytes: null, comm_frac: 0.1, idle_frac: null }];
  r.metrics.pipeline_timeline = { n_stages: 2, n_micro: 2, step: 'forward pass', wall_s: 1.0, intervals: [
    { stage: 0, mb: 0, start: 0.0, end: 0.3 }, { stage: 0, mb: 1, start: 0.3, end: 0.6 },
    { stage: 1, mb: 0, start: 0.3, end: 0.6 }, { stage: 1, mb: 1, start: 0.6, end: 0.9 }] };
  return r;
};

test('per-stage aggregation uses the max weights/peak and the mean comm/idle over tensor-parallel ranks', () => {
  const s = perStageOf(withStages());
  assert.equal(s.length, 2);
  assert.equal(s[0].ranks, 2); assert.equal(s[0].layers, 2);
  assert.ok(Math.abs(s[0].weightGB - 4) < 1e-9); assert.ok(Math.abs(s[0].peakGB - 6) < 1e-9);
  assert.ok(Math.abs(s[0].comm - 0.3) < 1e-9); assert.ok(Math.abs(s[0].idle - 0.4) < 1e-9);
  assert.equal(s[1].peakGB, null); assert.equal(s[1].idle, null); // missing stays missing, not zero
  assert.equal(perStageOf(rec('own-parallel', 1, 1, 1, 'x')), null);
});

test('timeline: idle from intervals and the theoretical bubble (p-1)/(m+p-1)', () => {
  const t = timelineOf(withStages());
  assert.ok(Math.abs(t.idleFromTimeline - (1 - 1.2 / 2)) < 1e-9); // busy 0.6 + 0.6 over 2 stages x 1.0 s
  assert.ok(Math.abs(t.theory - 1 / 3) < 1e-9);
  assert.equal(timelineOf(rec('own-parallel', 1, 2, 1, 'x')), null);
  assert.equal(recordsWithTimeline([withStages(), rec('own-parallel', 1, 1, 1, 'x')]).length, 1);
});

test('report: states facts, flags CPU-only data, and never writes analysis the author did not write', () => {
  const cpu = [rec('hf-single', 1, 1, 100, 'b', { env: { cuda_available: false, gpu_count: 0 } }), withStages({ env: { cuda_available: false, gpu_count: 0 } })];
  const md = buildReport({ rows: cpu, comm: [], notes: {} });
  assert.match(md, /DRAFT: no GPU results/);
  assert.match(md, /_TODO: written by the authors/);
  assert.doesNotMatch(md, /speedup|outperform|faster than/i, 'the generator must not invent conclusions');
  assert.match(md, /\| TP2×PP2 m=2 \|/);
  assert.match(buildReport({ rows: cpu, comm: [], notes: { analysis: 'MY ANALYSIS TEXT' } }), /MY ANALYSIS TEXT/);
  const gpu = [rec('hf-single', 1, 1, 100, 'b', { env: { cuda_available: true, gpu_count: 2, gpus: ['X'] } })];
  assert.doesNotMatch(buildReport({ rows: gpu, comm: [] }), /DRAFT: no GPU results/);
  assert.match(buildReport({ rows: [], comm: [] }), /No benchmark records loaded/);
});

test('tensor-parallel groups map to consecutive GPUs and report the link types they use', () => {
  const S = 'across CPU sockets (slowest)';
  const kinds = [['self', 'NVLink (4 links)', S, S], ['NVLink (4 links)', 'self', S, S], [S, S, 'self', 'PCIe (same switch)'], [S, S, 'PCIe (same switch)', 'self']];
  const topo = { n: 4, matrix: [], kinds };
  const g2 = tpGroupLinks(topo, 2);
  assert.deepEqual(g2.map((g) => g.gpus), [[0, 1], [2, 3]]);
  assert.deepEqual(g2[0].kinds, ['NVLink (4 links)']); assert.deepEqual(g2[1].kinds, ['PCIe (same switch)']);
  assert.ok(tpGroupLinks(topo, 4)[0].kinds.includes(S));
  assert.deepEqual(tpGroupLinks(null, 2), []);
});

test('checklist: performance items are only "met" with GPU data; CPU-only data is reported as cpu', () => {
  const mkRows = (env) => [rec('hf-single', 1, 1, 100, 'b', { env }), rec('own-parallel', 2, 1, 160, 'b', { env }),
    rec('own-parallel', 1, 2, 120, 'b', { micro: 2, bubble: 0.3, env })];
  const cpu = doneChecklist(mkRows({ cuda_available: false, gpu_count: 0 }), []);
  assert.equal(cpu.filter((i) => i.state === 'met').length, 0, 'no item may be met from CPU-only data');
  for (const id of ['baseline', 'tp', 'pp', 'bubble', 'mem']) assert.equal(cpu.find((i) => i.id === id).state, 'cpu', id);
  const gpu = doneChecklist(mkRows({ cuda_available: true, gpu_count: 2 }), []);
  for (const id of ['gpu', 'baseline', 'tp', 'pp', 'bubble', 'mem']) assert.equal(gpu.find((i) => i.id === id).state, 'met', id);
});
