# Traceability: PDF requirement → implementation → test → evidence status

Source: *AI Inference Optimization Track – Getting Started Guide*, Project 4 (pp. 10–11) and the general benchmarking method (p. 3).
`tests/test_traceability.py` checks that every path below exists and every status is from the allowed set.

Status values: **verified-gpu** (measured on real GPUs: 2 × Tesla T4, see `docs/environment.md`) ·
**verified-cpu** (implemented, tested on CPU/gloo) · **rehearsed-cpu** (whole pipeline executed end to end on CPU) ·
**untested** (written, never executed) · **needs-gpu** (produces its result only on GPUs; nothing measured yet).
A row can combine several (e.g. verified-cpu + verified-gpu): the logic is verified on CPU, the GPU evidence exists too.
Measured numbers and their analysis: `docs/report.md`; raw records in `results/full/` and `results/autopilot/`.

| ID | PDF requirement | Implementation | Test / evidence | Status |
|---|---|---|---|---|
| R1 | §3.1 Column- and row-parallel linear layers from scratch on `torch.distributed` + NCCL | `tp/layers.py`, `common/comm.py` | `tests/test_tp_layers.py`, `tests/test_gpu_nccl.py` (4 passed on 2 × T4, fp32 + fp16) | verified-cpu; NCCL verified-gpu |
| R2 | §3.2 Tensor-parallel transformer block, then a small full model; outputs match single-GPU | `tp/blocks.py`, `models/parallel_gpt.py`, `models/llama_parallel.py` | `tests/test_models_equivalence.py`, `tests/test_generation.py`, `tests/test_llama_hf.py`, `tests/test_gpu_nccl.py` | verified-cpu; GPU verified-gpu |
| R3 | §3.3 Pipeline parallelism: stages + micro-batching; measure the pipeline bubble | `pp/pipeline.py`, `pp/partition.py` | `tests/test_models_equivalence.py`, `tests/test_pipeline_timeline.py`, `tests/test_partition.py`, `results/full/plots/bubble.png` (bubble 0.08–0.25 measured vs 0.11–0.50 theory) | verified-cpu; bubble measured on GPU: verified-gpu |
| R4 | §3.4 Same model with DeepSpeed-Inference and vLLM `tensor_parallel_size` | `bench/compare_deepspeed.py`, `bench/compare_vllm.py` | none executed: neither library is installed on the measurement machine | untested; needs-gpu |
| R5 | §3.5 Combine TP and PP (TP × PP) and sweep configurations | `bench/sweep.py`, `bench/run_all.py` | `tests/test_models_equivalence.py`, `tests/test_run_all_rehearsal.py`, `results/full/raw.jsonl` (TP2×PP1 and TP1×PP2 swept on T4) | verified-cpu; rehearsed-cpu; TP2×PP1 + TP1×PP2 verified-gpu; TP2×PP2 needs-gpu (4 GPUs) |
| R6 | §3.6 Communication profiling (Nsight Systems or torch profiler) | `common/comm.py`, `bench/run_bench.py`, `launchers/profile_nsys.sh` | `tests/test_models_equivalence.py`, `tests/test_bench_smoke.py`, comm fraction per record in `results/full/raw.jsonl` | verified-cpu; torch profiler verified-gpu; nsys untested |
| R7 | §5 Experiments: TP 1/2/4, PP stages, TP × PP, micro-batch count, batch size and sequence length | `bench/sweep.py`, `bench/run_all.py` | `tests/test_run_all_rehearsal.py`, `results/autopilot/scaling/raw.jsonl` (TP 1/2, PP 1/2, micro 1–8, batch 1–64, seq 128–2048 on T4) | rehearsed-cpu; verified-gpu for TP/PP ≤ 2; TP=4 needs-gpu |
| R8 | §5 Experiment: NVLink vs PCIe | `bench/comm_microbench.py`, `bench/analyze_comm.py`, `server/readiness.py` | `tests/test_bench_smoke.py`, `tests/test_readiness.py`, `results/full/comm.jsonl` (PCIe/PHB measured: 4.0 GB/s all-reduce, 9.6–10.0 GB/s P2P) | tooling verified-cpu; PCIe/PHB verified-gpu; NVLink-vs-PCIe needs-gpu (T4 has no NVLink) |
| R9 | §5 Experiment: communication share of time | `common/comm.py`, `bench/run_bench.py` | `tests/test_pipeline_timeline.py`, `tests/test_bench_smoke.py`, `comm_frac` column of `results/full/plots/summary.md` (0.05–0.39 measured) | verified-cpu; verified-gpu |
| R10 | §6 Metrics: throughput, scaling efficiency, latency | `bench/run_bench.py`, `bench/analyze.py`, `frontend/src/lib/analyze.js` | `tests/test_analyze.py`, `frontend/test/analyze.test.js`, `results/autopilot/scaling/plots/summary.md` | verified-cpu; verified-gpu |
| R11 | §6 Metrics: memory per GPU, communication time fraction, pipeline bubble percent | `bench/run_bench.py`, `pp/pipeline.py` | `tests/test_pipeline_timeline.py`, `tests/test_bench_smoke.py`, weight/peak bytes per rank in `results/full/raw.jsonl` | verified-cpu; verified-gpu |
| R12 | §2 "metrics collected per stage" | `bench/run_bench.py`, `frontend/src/components/Stages.jsx` | `tests/test_pipeline_timeline.py`, `frontend/test/analyze.test.js` | verified-cpu |
| R13 | §9 Done: outputs match single-GPU | `tests/workers.py`, `tests/workers_llama.py`, `tests/workers_gpu.py` | `tests/test_models_equivalence.py`, `tests/test_gpu_nccl.py` (4 passed, 6 skipped for 4 GPUs, 5 bf16 deselected) | verified-cpu; GPU verified-gpu |
| R14 | §9 Done: scaling curves for TP, PP and combinations | `bench/analyze.py`, `frontend/src/components/Charts.jsx` | `frontend/scripts/ssr-smoke.mjs`, scaling plots in `results/full/plots/` | tooling verified-cpu; verified-gpu |
| R15 | §9 Done: comparison with a library | `bench/compare_deepspeed.py`, `bench/compare_vllm.py` | none executed | untested; needs-gpu |
| R16 | §9 Done: communication analysis | `bench/comm_microbench.py`, `bench/analyze_comm.py`, `frontend/src/components/CommCharts.jsx` | `tests/test_bench_smoke.py`, `results/full/plots/allreduce.png`, `results/full/plots/p2p_matrix_all2.png` | tooling verified-cpu; verified-gpu |
| R17 | §10 Deliverables: code, benchmark data and plots, interconnect analysis, report and demo | `bench/make_report.py`, `frontend/src/lib/report.js`, `scripts/demo.py` | `docs/report.md` (written from the measured data), `results/full/plots/`, `results/full/report_draft.md` | tooling verified-cpu; data and report verified-gpu |
| R18 | §11 Verify numerical equivalence with the single-GPU model | `tests/workers.py`, `tests/workers_gpu.py` | `tests/test_models_equivalence.py`, `tests/test_gpu_nccl.py` | verified-cpu; GPU verified-gpu |
| R19 | §11 Record topology, driver, NCCL and library versions | `common/envinfo.py`, `server/readiness.py` | `tests/test_bench_smoke.py`, `tests/test_readiness.py`, `docs/environment.md`, `results/full/env.json` | verified-cpu; verified-gpu |
| R20 | §11 Report real numbers; near-linear scaling is rarely achieved | `frontend/src/lib/analyze.js`, `frontend/src/lib/report.js` | `frontend/test/analyze.test.js`, `docs/report.md` (0.42–1.29 measured efficiency; where >1 happens it is explained) | verified-cpu; verified-gpu |
| R21 | §11 Hardware access is the main risk: secure it in week 1; check topology | `server/readiness.py`, `launchers/week1_baseline.sh`, `docs/gpu_day.md` | `tests/test_readiness.py`, `docs/environment.md` (2 × T4 secured, PHB topology recorded) | verified-cpu; hardware secured verified-gpu |
| R22 | p.3 Method: warm up, fix seeds, same workload for every system, keep raw logs and configs | `bench/run_bench.py`, `common/utils.py` | `tests/test_bench_smoke.py`, `results/full/kaggle_run.log` (whole session stdout), `results/autopilot/autopilot.log` | verified-cpu; verified-gpu |
| R23 | p.3 Method: compare against the strong existing tool and say where you win or lose | `bench/compare_deepspeed.py`, `bench/compare_vllm.py`, `bench/analyze.py` | none executed | untested; needs-gpu |
| R24 | §7 Suggested repository structure | `tp/layers.py`, `pp/pipeline.py`, `models/config.py`, `launchers/serve.sh`, `bench/run_bench.py`, `results/.gitkeep`, `tests/conftest.py`, `docs/architecture.md` | `tests/test_traceability.py` | verified-cpu |
| R25 | §1 Premise: a model that does not fit on one GPU (and §6 memory per GPU): check it BEFORE renting GPUs | `bench/plan.py`, `server/app.py`, `frontend/src/components/Planner.jsx` | `tests/test_plan.py`, `tests/test_server.py`, `results/autopilot/premise/raw.jsonl` (llama-8b: OOM on one T4, 8.03–8.56 GB/GPU when split) | verified-cpu; premise confirmed on hardware: verified-gpu |
| R26 | Hands-free operation: "we just need the GPU access" (user requirement; automates PDF §8 weeks 1, 7-9) | `bench/autopilot.py`, `launchers/autopilot.sh`, `models/make_checkpoint.py`, `frontend/src/components/Autopilot.jsx` | `tests/test_autopilot.py`, `tests/test_make_checkpoint.py`, `results/autopilot/AUTOPILOT_SUMMARY.md` (mode gpu, state done) | verified-cpu (CPU rehearsal); GPU verified-gpu |
| R27 | Dashboard styling and animations (user requirement) | `frontend/src/styles.css`, `frontend/src/lib/motion.js`, `frontend/src/components/Kpis.jsx` | `tests/test_frontend_motion.py`, `frontend/test/autopilot.test.js` | verified-cpu (Firefox only) |

## What the matrix says in one line
Every requirement has code, and R1–R3, R5–R14, R16–R22, R25–R26 now have real GPU measurements from a 2 × Tesla T4
session (`docs/report.md`). Still open: the three library comparisons (R4, R15, R23 — DeepSpeed and vLLM are not
installed on the measurement machine), the NVLink half of R8 and TP=4 in R7 (both need hardware with more GPUs or an
NVLink pair), and Nsight profiling in R6.
