// Static status of the 10-week plan (PDF s8). Mirrors docs/week-by-week.md; update both together.
// states: verified-cpu | scripted | draft
export const WEEKS = [
  { week: 1, title: 'Hardware, topology check, single-GPU baseline', state: 'scripted', where: 'launchers/week1_baseline.sh, bench/run_all.py', todo: 'Secure GPU access, run, fill docs/environment.md' },
  { week: 2, title: 'Column/row-parallel linear layers + correctness', state: 'verified-cpu', where: 'tp/layers.py, tests/test_tp_layers.py', todo: 'Run GPU/NCCL tests; agree tolerance' },
  { week: 3, title: 'Tensor-parallel transformer block', state: 'verified-cpu', where: 'tp/blocks.py, models/llama_parallel.py', todo: 'Same GPU run' },
  { week: 4, title: 'Full small model with tensor parallelism', state: 'verified-cpu', where: 'models/*, models/hf_loader.py', todo: "Run on the client's model if supported" },
  { week: 5, title: 'Pipeline stages and micro-batching', state: 'verified-cpu', where: 'pp/', todo: 'Real bubble numbers need GPUs' },
  { week: 6, title: 'TP × PP combination', state: 'verified-cpu', where: 'tests (2,2) cases, bench/sweep.py', todo: 'Needs ≥ 4 GPUs on real hardware' },
  { week: 7, title: 'DeepSpeed-Inference / vLLM comparison', state: 'scripted', where: 'bench/compare_deepspeed.py, compare_vllm.py (untested)', todo: 'Install, pin versions, run' },
  { week: 8, title: 'Scaling sweeps and communication profiling', state: 'scripted', where: 'bench/sweep.py, run_all.py, comm_microbench.py', todo: 'Run on GPUs' },
  { week: 9, title: 'Analysis by interconnect, optimization', state: 'scripted', where: 'bench/analyze*.py, --pp-scatter', todo: 'Real data; NVLink vs PCIe needs both' },
  { week: 10, title: 'Report, demo', state: 'draft', where: 'bench/make_report.py, scripts/demo.py, this dashboard', todo: 'Human-written analysis from measured data' },
];
export const STATE_TEXT = {
  'verified-cpu': 'Code verified on CPU',
  scripted: 'Scripted, not run (needs GPUs)',
  draft: 'Draft tooling only',
};
