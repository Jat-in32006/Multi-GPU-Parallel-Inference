# 10-week plan: what exists vs what still needs GPUs (PDF s8)
Legend: VERIFIED-CPU = written and tested on CPU/gloo | VERIFIED-GPU = measured on real GPUs (2 x Tesla T4, see docs/environment.md) | SCRIPTED = written, not runnable without GPUs (untested) | GPU-NEEDED = the numbers only exist after running on the real machine

| Wk | PDF deliverable | State | Where | Remaining |
|---|---|---|---|---|
| 1 | Hardware, topology, single-GPU baseline | VERIFIED-GPU | `launchers/week1_baseline.sh`, `bench/run_all.py`, `docs/environment.md` | Done on 2 x T4 (hf-single 274.0 tok/s); remaining TP=4 scaling + NVLink comparison are hardware-gated |
| 2 | Column/row-parallel layers + correctness | VERIFIED-CPU | `tp/layers.py`, `tests/test_tp_layers.py`, `tests/test_gpu_nccl.py` | Run GPU/NCCL tests, agree tolerance (D7) |
| 3 | TP transformer block | VERIFIED-CPU | `tp/blocks.py`, `models/llama_parallel.py`, tests incl. vs Hugging Face | Same GPU run |
| 4 | Full small model with TP | VERIFIED-CPU | `models/parallel_gpt.py`, `models/llama_parallel.py`, `models/hf_loader.py` | Run on the client's model if it is in the supported family (D2) |
| 5 | Pipeline stages + micro-batching | VERIFIED-CPU | `pp/`, bubble pass in `bench/run_bench.py` | Real bubble numbers (GPU-NEEDED) |
| 6 | TP x PP | VERIFIED-CPU | (2,2) cases in tests; `bench/sweep.py` | Needs >=4 GPUs on real hardware |
| 7 | DeepSpeed-Inference / vLLM comparison | VERIFIED-GPU | `bench/compare_deepspeed.py`, `bench/compare_vllm.py`, `results/libs/raw.jsonl` | Done: DeepSpeed 173.8 tok/s, vLLM 695.4 vs own 194.6 at b8 s128 nt16 on 2 x T4 |
| 8 | Scaling sweeps + communication profiling | VERIFIED-GPU | `bench/sweep.py`, `bench/run_all.py`, `common/comm.py`, `bench/comm_microbench.py`, `results/full/raw.jsonl`, `comm.jsonl` | Done on 2 x T4 (TP1/2, PP1/2, PCIe/PHB measured); remaining: TP=4, Nsight profiling (hardware-gated) |
| 9 | Analysis by interconnect, optimization | VERIFIED-GPU | `bench/analyze.py`, `bench/analyze_comm.py`, `--pp-scatter`, `results/full/plots/summary.md` | Done: comm share 0.05-0.39 measured; NVLink-vs-PCIe still needs NVLink hardware |
| 10 | Report, demo | Draft generator + CPU demo + results dashboard | `bench/make_report.py`, `docs/report_template.md`, `scripts/demo.py`, `frontend/`, `server/` (see `docs/dashboard.md`) | Human-written analysis from measured data; demo on GPUs |

Fastest route to real numbers without the client's machine: `notebooks/gpu_run_2gpu.ipynb` (2 GPUs; covers Weeks 1, 2-6 on GPU, 8 and most of 9 for TP=2/PP=2; not TP=4, not a true NVLink comparison; untested on Kaggle) - see `docs/get_gpus.md`.

Interface to all of the above: the dashboard (`docs/dashboard.md`): Readiness, Runs (programme, GPU tests), Results (scaling, per-stage timeline), Report. Day-one steps: `docs/gpu_day.md`.

Benchmark numbers now exist for 2 x T4 (see docs/report.md and docs/traceability.md). TP=4 and NVLink comparisons remain hardware-gated.

Remaining work, divided across the four team members (what runs on the 2 x T4 we still have, what needs no GPU, and what is hardware-gated): `docs/remaining-work-split.md`.
