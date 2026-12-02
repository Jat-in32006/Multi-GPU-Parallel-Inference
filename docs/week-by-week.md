# 10-week plan: what exists vs what still needs GPUs (PDF s8)
Legend: VERIFIED-CPU = written and tested on CPU/gloo | SCRIPTED = written, not runnable without GPUs (untested) | GPU-NEEDED = the numbers only exist after running on the real machine

| Wk | PDF deliverable | State | Where | Remaining |
|---|---|---|---|---|
| 1 | Hardware, topology, single-GPU baseline | SCRIPTED | `launchers/week1_baseline.sh`, `bench/run_all.py --skip ...`, `scripts/record_env.py`, `--impl hf/reference` | Secure access; run; fill `docs/environment.md` |
| 2 | Column/row-parallel layers + correctness | VERIFIED-CPU | `tp/layers.py`, `tests/test_tp_layers.py`, `tests/test_gpu_nccl.py` | Run GPU/NCCL tests, agree tolerance (D7) |
| 3 | TP transformer block | VERIFIED-CPU | `tp/blocks.py`, `models/llama_parallel.py`, tests incl. vs Hugging Face | Same GPU run |
| 4 | Full small model with TP | VERIFIED-CPU | `models/parallel_gpt.py`, `models/llama_parallel.py`, `models/hf_loader.py` | Run on the client's model if it is in the supported family (D2) |
| 5 | Pipeline stages + micro-batching | VERIFIED-CPU | `pp/`, bubble pass in `bench/run_bench.py` | Real bubble numbers (GPU-NEEDED) |
| 6 | TP x PP | VERIFIED-CPU | (2,2) cases in tests; `bench/sweep.py` | Needs >=4 GPUs on real hardware |
| 7 | DeepSpeed-Inference / vLLM comparison | SCRIPTED (untested) | `bench/compare_deepspeed.py`, `bench/compare_vllm.py`, `run_all.py --skip` stages | Install, pin versions, fix API drift, run |
| 8 | Scaling sweeps + communication profiling | SCRIPTED | `bench/sweep.py`, `bench/run_all.py`, `common/comm.py`, `--torch-profiler`, `launchers/profile_nsys.sh`, `bench/comm_microbench.py` | Run (GPU-NEEDED) |
| 9 | Analysis by interconnect, optimization | SCRIPTED + one optimisation implemented | `bench/analyze.py`, `bench/analyze_comm.py`, `--pp-scatter` (verified equivalent on CPU) | Real data; decide whether scatter helps by measuring; NVLink vs PCIe needs hardware with both (D1) |
| 10 | Report, demo | Draft generator + CPU demo + results dashboard | `bench/make_report.py`, `docs/report_template.md`, `scripts/demo.py`, `frontend/`, `server/` (see `docs/dashboard.md`) | Human-written analysis from measured data; demo on GPUs |

Fastest route to real numbers without the client's machine: `notebooks/gpu_run_2gpu.ipynb` (2 GPUs; covers Weeks 1, 2-6 on GPU, 8 and most of 9 for TP=2/PP=2; not TP=4, not a true NVLink comparison; untested on Kaggle) - see `docs/get_gpus.md`.

Interface to all of the above: the dashboard (`docs/dashboard.md`): Readiness, Runs (programme, GPU tests), Results (scaling, per-stage timeline), Report. Day-one steps: `docs/gpu_day.md`.

No benchmark number exists yet. Nothing in this repo claims performance.
