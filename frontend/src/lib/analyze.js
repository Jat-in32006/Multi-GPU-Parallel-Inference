// Pure data logic for the dashboard. Mirrors bench/analyze.py (baseline matching ignores the run label).
// Nothing here invents data: missing values stay null and the checklist reports what is absent.

export function parseJsonl(text) {
  const records = [];
  const errors = [];
  text.split(/\r?\n/).forEach((line, i) => {
    if (!line.trim()) return;
    try {
      records.push(JSON.parse(line));
    } catch (e) {
      errors.push(`line ${i + 1}: ${e.message}`);
    }
  });
  return { records, errors };
}

export const isBench = (r) => !!(r && r.config && r.metrics && r.system);
export const isComm = (r) => !!(r && r.system === 'comm-microbench' && Array.isArray(r.allreduce));

export const BASELINE_SYSTEMS = ['own-reference', 'hf-single'];
export const LIBRARY_SYSTEMS = ['deepspeed', 'vllm'];

export const wkey = (r) => {
  const c = r.config;
  return [c.preset, c.batch, c.seq, c.new_tokens, c.dtype].join('|');
};
export const fkey = (r) => wkey(r) + '|' + (r.label || '');

export function workloadText(r) {
  const c = r.config;
  const mode = c.new_tokens ? `${c.new_tokens} new tokens` : 'prefill';
  return `${c.preset} · batch ${c.batch} · seq ${c.seq} · ${mode} · ${c.dtype}` + (r.label ? ` · [${r.label}]` : '');
}

export function sysName(r) {
  const c = r.config;
  if (r.system === 'own-reference') return 'single-GPU ref';
  if (r.system === 'hf-single') return 'single-GPU HF';
  if (LIBRARY_SYSTEMS.includes(r.system)) return `${r.system} TP${c.tp}` + (c.pp > 1 ? `×PP${c.pp}` : '');
  return `TP${c.tp}×PP${c.pp}` + (c.pp > 1 ? ` m=${c.micro_batches}` : '') + (c.pp_scatter ? ' +scatter' : '');
}

export function kindOf(r) {
  if (BASELINE_SYSTEMS.includes(r.system)) return 'baseline';
  if (LIBRARY_SYSTEMS.includes(r.system)) return r.system;
  const { tp, pp } = r.config;
  if (tp > 1 && pp > 1) return 'TP×PP';
  if (pp === 1 && tp > 1) return 'TP only';
  if (tp === 1 && pp > 1) return 'PP only';
  return 'single-process (own code)';
}

// keep the micro-batch setting with the highest throughput for each (workload+label, system, tp, pp, scatter)
export function bestPerConfig(rows) {
  const best = new Map();
  for (const r of rows) {
    const c = r.config;
    const k = [fkey(r), r.system, c.tp, c.pp, !!c.pp_scatter].join('#');
    const cur = best.get(k);
    if (!cur || r.metrics.tokens_per_s > cur.metrics.tokens_per_s) best.set(k, r);
  }
  return [...best.values()];
}

// single-GPU baseline tokens/s per workload (label ignored); prefers true baselines over own-parallel at 1 GPU
export function baselines(rows) {
  const base = new Map();
  for (const r of rows) {
    if (r.config.gpus !== 1 || ![...BASELINE_SYSTEMS, 'own-parallel'].includes(r.system)) continue;
    const k = wkey(r);
    const isTrue = BASELINE_SYSTEMS.includes(r.system);
    const cur = base.get(k);
    if (!cur || (isTrue && !cur.isTrue)) base.set(k, { tps: r.metrics.tokens_per_s, isTrue, system: r.system });
  }
  return base;
}

const gb = (x) => (x == null ? null : x / 1e9);

export function summarize(rows) {
  const base = baselines(rows);
  return bestPerConfig(rows)
    .map((r) => {
      const c = r.config;
      const m = r.metrics;
      const b = base.get(wkey(r));
      const peaks = (m.peak_mem_bytes_per_gpu || []).filter((x) => x != null);
      return {
        fkey: fkey(r),
        workload: workloadText(r),
        name: sysName(r),
        system: r.system,
        kind: kindOf(r),
        gpus: c.gpus,
        tp: c.tp,
        pp: c.pp,
        micro: c.micro_batches,
        scatter: !!c.pp_scatter,
        tps: m.tokens_per_s,
        baselineTps: b ? b.tps : null,
        eff: b ? m.tokens_per_s / b.tps / c.gpus : null,
        latency: m.latency_s_mean,
        p95: m.latency_s_p95 ?? null,
        ttft: m.ttft_s ?? null,
        tpot: m.tpot_s ?? null,
        comm: m.comm_fraction_mean ?? null,
        bubble: m.bubble_measured_idle_frac ?? null,
        bubbleTheory: c.pp > 1 ? m.bubble_theoretical ?? null : null,
        weightGB: (m.weight_bytes_per_gpu || []).length ? gb(Math.max(...m.weight_bytes_per_gpu)) : null,
        peakGB: peaks.length ? gb(Math.max(...peaks)) : null,
      };
    })
    .sort((a, b) => a.fkey.localeCompare(b.fkey) || a.gpus - b.gpus || a.name.localeCompare(b.name));
}

export function workloads(rows) {
  const counts = new Map();
  for (const r of rows) {
    const k = fkey(r);
    const cur = counts.get(k) || { key: k, text: workloadText(r), n: 0 };
    cur.n += 1;
    counts.set(k, cur);
  }
  return [...counts.values()].sort((a, b) => b.n - a.n);
}

// scaling series for a chart: metric 'tps' | 'eff'
export function scalingSeries(sumRows, metric) {
  const groups = { 'TP only': [], 'PP only': [], 'TP×PP': [], deepspeed: [], vllm: [] };
  const own = sumRows.filter((s) => s.system === 'own-parallel');
  for (const s of own) {
    const y = metric === 'tps' ? s.tps : s.eff;
    if (y == null) continue;
    const pt = { x: s.gpus, y, label: s.name };
    if (s.kind === 'TP×PP') groups['TP×PP'].push(pt);
    if (s.pp === 1) groups['TP only'].push(pt); // includes the 1-GPU anchor
    if (s.tp === 1) groups['PP only'].push(pt);
  }
  for (const s of sumRows.filter((x) => LIBRARY_SYSTEMS.includes(x.system))) {
    const y = metric === 'tps' ? s.tps : s.eff;
    if (y != null) groups[s.system].push({ x: s.gpus, y, label: s.name });
  }
  const series = Object.entries(groups)
    .map(([name, pts]) => ({ name, points: dedupeBestX(pts).sort((a, b) => a.x - b.x) }))
    .filter((s) => s.points.length);
  const baseTps = sumRows.find((s) => s.baselineTps != null)?.baselineTps ?? null;
  if (baseTps != null) {
    const xs = [1, ...new Set(sumRows.map((s) => s.gpus))].sort((a, b) => a - b);
    series.push({
      name: 'ideal (linear)',
      dashed: true,
      points: xs.map((x) => ({ x, y: metric === 'tps' ? baseTps * x : 1, label: 'ideal' })),
    });
  }
  return series;
}

function dedupeBestX(pts) {
  const m = new Map();
  for (const p of pts) if (!m.has(p.x) || p.y > m.get(p.x).y) m.set(p.x, p);
  return [...m.values()];
}

export function bubbleSeries(rows) {
  const by = new Map();
  for (const r of rows) {
    const c = r.config;
    const m = r.metrics;
    if (r.system !== 'own-parallel' || c.pp <= 1 || m.bubble_measured_idle_frac == null) continue;
    const k = `TP${c.tp}×PP${c.pp}${c.pp_scatter ? ' +scatter' : ''}`;
    if (!by.has(k)) by.set(k, []);
    by.get(k).push({ x: c.micro_batches, y: m.bubble_measured_idle_frac, theory: m.bubble_theoretical });
  }
  const out = [];
  for (const [k, pts] of by) {
    pts.sort((a, b) => a.x - b.x);
    out.push({ name: `measured ${k}`, points: pts.map((p) => ({ x: p.x, y: p.y })) });
    out.push({ name: `theory PP${k.split('PP')[1].split(' ')[0]}`, dashed: true, points: pts.map((p) => ({ x: p.x, y: p.theory })) });
  }
  const seen = new Set();
  return out.filter((s) => (seen.has(s.name) ? false : seen.add(s.name)));
}

export function hasGpuData(rows) {
  return rows.some((r) => r.env && r.env.cuda_available && r.env.gpu_count > 0);
}

export function topologyText(rows) {
  const t = rows.map((r) => r.env && r.env.topology).find((x) => x && !String(x).startsWith('unavailable'));
  return t || null;
}

// Definition of done (PDF p.11), derived from LOADED data only. 'manual' = cannot be derived from benchmark records.
export function doneChecklist(rows, comm) {
  const has = (f) => rows.some(f);
  const own = rows.filter((r) => r.system === 'own-parallel');
  const gpu = hasGpuData(rows);
  const item = (id, label, state, detail) => ({ id, label, state, detail });
  const labels = new Set(comm.map((c) => c.label || 'run'));
  // Performance-type evidence only counts as 'met' when the data comes from real GPUs. Records that exist but come from
  // CPU/gloo runs are reported as 'cpu' (present, not GPU evidence) so a demo sample can never look like finished results.
  const ev = (present, detail = '') =>
    present ? (gpu ? ['met', detail] : ['cpu', (detail ? detail + ' ' : '') + 'Present only in CPU/gloo records: not GPU evidence.']) : ['missing', detail];
  const mk = (id, label, present, detail = '') => { const [st, d] = ev(present, detail); return item(id, label, st, d); };
  return [
    item('gpu', 'Results come from real GPUs', gpu ? 'met' : 'missing',
      gpu ? 'CUDA GPUs recorded in the environment.' : 'No CUDA GPU in the loaded environments (CPU/gloo or no data): validates the pipeline, not performance.'),
    item('match', 'Outputs match single-GPU results', 'manual',
      'Not derivable from benchmark records. Evidence: pytest equivalence tests (CPU/gloo passed, and GPU/NCCL passed on 2 GPUs: 4 passed, 6 skipped for 4-GPU cases; see docs/report.md §4).'),
    mk('baseline', 'Single-GPU baseline measured', has((r) => BASELINE_SYSTEMS.includes(r.system)), 'Needed to compute scaling efficiency (PDF: "Single GPU, if the model fits").'),
    mk('tp', 'Scaling curve: tensor parallel (TP > 1)', own.some((r) => r.config.tp > 1 && r.config.pp === 1)),
    mk('pp', 'Scaling curve: pipeline parallel (PP > 1)', own.some((r) => r.config.pp > 1 && r.config.tp === 1)),
    mk('tppp', 'TP × PP combinations', own.some((r) => r.config.tp > 1 && r.config.pp > 1),
      own.some((r) => r.config.tp > 1 && r.config.pp > 1) ? ''
        : 'Requires TP>1 and PP>1 together (e.g. TP2×PP2 on ≥ 4 GPUs). TP2×PP1 and TP1×PP2 are covered by the TP and PP curves above.'),
    mk('lib', 'Comparison with a library (DeepSpeed-Inference / vLLM)', has((r) => LIBRARY_SYSTEMS.includes(r.system))),
    mk('comm', 'Communication time fraction measured', own.some((r) => r.config.gpus > 1 && (r.metrics.comm_fraction_mean ?? 0) > 0)),
    mk('bubble', 'Pipeline bubble measured', own.some((r) => r.metrics.bubble_measured_idle_frac != null)),
    mk('mem', 'Memory per GPU recorded', has((r) => (r.metrics.weight_bytes_per_gpu || []).length > 0)),
    mk('interconnect', 'Interconnect analysis (microbenchmark on ≥ 2 link types + topology)',
      !!(comm.length && labels.size >= 2 && topologyText(rows)),
      comm.length ? `${comm.length} microbenchmark run(s), ${labels.size} label(s); topology ${topologyText(rows) ? 'recorded' : 'not recorded'}.`
        + (labels.size < 2 ? ' A second link type is needed: the 2 × T4 have no NVLink, so only PCIe/PHB could be measured.' : '')
        : 'No microbenchmark loaded.'),
  ];
}

export function toCsv(sumRows) {
  const cols = ['workload', 'name', 'system', 'gpus', 'tp', 'pp', 'micro', 'scatter', 'tps', 'eff', 'latency', 'p95', 'ttft', 'tpot', 'comm', 'bubble', 'bubbleTheory', 'weightGB', 'peakGB'];
  const esc = (v) => (v == null ? '' : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  return [cols.join(','), ...sumRows.map((s) => cols.map((c) => esc(s[c])).join(','))].join('\n');
}

// ---- per-stage metrics and pipeline timeline (PDF s2: "metrics collected per stage") ----
const avg = (xs) => { const v = xs.filter((x) => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };

export function perStageOf(r) {
  const pr = r?.metrics?.per_rank;
  if (!pr || !pr.length) return null;
  const by = new Map();
  for (const x of pr) {
    const k = x.pp_rank ?? 0;
    if (!by.has(k)) by.set(k, []);
    by.get(k).push(x);
  }
  return [...by.entries()].sort((a, b) => a[0] - b[0]).map(([stage, xs]) => {
    const peaks = xs.map((x) => x.peak_bytes).filter((v) => v != null);
    return {
      stage, ranks: xs.length, layers: xs[0].layers ?? null,
      weightGB: Math.max(...xs.map((x) => x.weight_bytes || 0)) / 1e9,
      peakGB: peaks.length ? Math.max(...peaks) / 1e9 : null,
      comm: avg(xs.map((x) => x.comm_frac)), idle: avg(xs.map((x) => x.idle_frac)),
    };
  });
}

export function timelineOf(r) {
  const t = r?.metrics?.pipeline_timeline;
  if (!t || !t.intervals || !t.intervals.length || !(t.wall_s > 0)) return null;
  const busy = new Array(t.n_stages).fill(0);
  for (const iv of t.intervals) busy[iv.stage] += iv.end - iv.start;
  const idleFromTimeline = 1 - busy.reduce((a, b) => a + b, 0) / (t.n_stages * t.wall_s);
  return { ...t, busy, idleFromTimeline, theory: (t.n_stages - 1) / (t.n_micro + t.n_stages - 1) };
}

export function recordsWithTimeline(rows) {
  return rows.filter((r) => r.system === 'own-parallel' && timelineOf(r))
    .sort((a, b) => a.config.pp - b.config.pp || a.config.tp - b.config.tp || a.config.micro_batches - b.config.micro_batches);
}

// Which link types would each tensor-parallel group use? Our layout puts TP ranks of one stage on consecutive GPU indices
// (global_rank = pp_rank * tp + tp_rank, GPU index = rank under torchrun), so group g = GPUs [g*tp, g*tp+tp).
export function tpGroupLinks(topo, tp) {
  if (!topo || !topo.kinds || tp < 1 || topo.n < tp) return [];
  const groups = [];
  for (let g = 0; g + tp <= topo.n; g += tp) {
    const gpus = Array.from({ length: tp }, (_, k) => g + k);
    const kinds = new Set();
    for (let a = 0; a < gpus.length; a++) for (let b = a + 1; b < gpus.length; b++) kinds.add(topo.kinds[gpus[a]][gpus[b]]);
    groups.push({ gpus, kinds: [...kinds] });
  }
  return groups;
}
