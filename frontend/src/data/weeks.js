// Static status of the 10-week plan (PDF s8). Mirrors docs/week-by-week.md; update both together.
// states: verified-cpu | verified-gpu | scripted | draft
export const WEEKS = [
  { week: 1, title: 'Hardware, topology check, single-GPU baseline', state: 'verified-gpu', where: 'launchers/week1_baseline.sh, bench/run_all.py, docs/environment.md', todo: 'Done on 2 x T4: hf-single 274.0 tok/s; remaining TP=4 scaling and NVLink comparison are hardware-gated' },
  { week: 2, title: 'Column/row-parallel linear layers + correctness', state: 'verified-cpu', where: 'tp/layers.py, tests/test_tp_layers.py', todo: 'Run GPU/NCCL tests; agree tolerance' },
  { week: 3, title: 'Tensor-parallel transformer block', state: 'verified-cpu', where: 'tp/blocks.py, models/llama_parallel.py', todo: 'Same GPU run' },
  { week: 4, title: 'Full small model with tensor parallelism', state: 'verified-cpu', where: 'models/*, models/hf_loader.py', todo: "Run on the client's model if supported" },
  { week: 5, title: 'Pipeline stages and micro-batching', state: 'verified-cpu', where: 'pp/', todo: 'Real bubble numbers need GPUs' },
  { week: 6, title: 'TP × PP combination', state: 'verified-cpu', where: 'tests (2,2) cases, bench/sweep.py', todo: 'Needs ≥ 4 GPUs on real hardware' },
  { week: 7, title: 'DeepSpeed-Inference / vLLM comparison', state: 'verified-gpu', where: 'bench/compare_deepspeed.py, bench/compare_vllm.py, results/libs/raw.jsonl', todo: 'Done: DeepSpeed 173.8 tok/s, vLLM 695.4 vs own 194.6 at b8 s128 nt16 on 2 x T4' },
  { week: 8, title: 'Scaling sweeps and communication profiling', state: 'verified-gpu', where: 'bench/sweep.py, run_all.py, comm_microbench.py, results/full/raw.jsonl, comm.jsonl', todo: 'Done on 2 x T4 (TP1/2, PP1/2, PCIe/PHB measured); remaining: TP=4, Nsight profiling (hardware-gated)' },
  { week: 9, title: 'Analysis by interconnect, optimization', state: 'verified-gpu', where: 'bench/analyze*.py, --pp-scatter, results/full/plots/summary.md', todo: 'Done: comm share 0.05-0.39 measured; NVLink-vs-PCIe still needs NVLink hardware' },
  { week: 10, title: 'Report, demo', state: 'draft', where: 'bench/make_report.py, scripts/demo.py, this dashboard', todo: 'Human-written analysis from measured data' },
];
export const STATE_TEXT = {
  'verified-cpu': 'Code verified on CPU',
  'verified-gpu': 'Verified on real GPUs',
  scripted: 'Scripted, not run (needs GPUs)',
  draft: 'Draft tooling only',
};
