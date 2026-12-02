# Traceability: PDF requirement → implementation → test → evidence status

Source: *AI Inference Optimization Track – Getting Started Guide*, Project 4 (pp. 10–11) and the general benchmarking method (p. 3).
`tests/test_traceability.py` checks that every path below exists and every status is from the allowed set.

Status values: **verified-cpu** (implemented, tested on CPU/gloo) · **rehearsed-cpu** (whole pipeline executed end to end on CPU) ·
**untested** (written, never executed) · **needs-gpu** (produces its result only on GPUs; nothing measured yet).
A row can combine two (e.g. verified-cpu + needs-gpu): the logic is verified, the GPU evidence is missing.

| ID | PDF requirement | Implementation | Test / evidence | Status |
|---|---|---|---|---|
| R1 | §3.1 Column- and row-parallel linear layers from scratch on `torch.distributed` + NCCL | `tp/layers.py`, `common/comm.py` | `tests/test_tp_layers.py`, `tests/test_gpu_nccl.py` | verified-cpu; NCCL: needs-gpu |
| R2 | §3.2 Tensor-parallel transformer block, then a small full model; outputs match single-GPU | `tp/blocks.py`, `models/parallel_gpt.py`, `models/llama_parallel.py` | `tests/test_models_equivalence.py`, `tests/test_generation.py`, `tests/test_llama_hf.py` | verified-cpu; GPU: needs-gpu |
| R3 | §3.3 Pipeline parallelism: stages + micro-batching; measure the pipeline bubble | `pp/pipeline.py`, `pp/partition.py` | `tests/test_models_equivalence.py`, `tests/test_pipeline_timeline.py`, `tests/test_partition.py` | verified-cpu; real bubble: needs-gpu |
| R4 | §3.4 Same model with DeepSpeed-Inference and vLLM `tensor_parallel_size` | `bench/compare_deepspeed.py`, `bench/compare_vllm.py` | vLLM call pattern checked against vLLM's published example (not executed) | untested; needs-gpu |
| R5 | §3.5 Combine TP and PP (TP × PP) and sweep configurations | `bench/sweep.py`, `bench/run_all.py` | `tests/test_models_equivalence.py` (2×2 cases), `tests/test_server.py` (programme preview), `tests/test_run_all_rehearsal.py` | verified-cpu; rehearsed-cpu; GPU: needs-gpu |
| R6 | §3.6 Communication profiling (Nsight Systems or torch profiler) | `common/comm.py`, `bench/run_bench.py`, `launchers/profile_nsys.sh` | `tests/test_models_equivalence.py` (all-reduce counts), `tests/test_bench_smoke.py` | verified-cpu (call counts, torch profiler); nsys: untested |
| R7 | §5 Experiments: TP 1/2/4, PP stages, TP × PP, micro-batch count, batch size and sequence length | `bench/sweep.py`, `bench/run_all.py` | `tests/test_run_all_rehearsal.py` | rehearsed-cpu; needs-gpu |
| R8 | §5 Experiment: NVLink vs PCIe | `bench/comm_microbench.py`, `bench/analyze_comm.py`, `server/readiness.py` | `tests/test_bench_smoke.py`, `tests/test_readiness.py` | tooling verified-cpu; needs-gpu (and hardware with both links) |
| R9 | §5 Experiment: communication share of time | `common/comm.py`, `bench/run_bench.py` | `tests/test_pipeline_timeline.py`, `tests/test_bench_smoke.py` | verified-cpu; needs-gpu |
| R10 | §6 Metrics: throughput, scaling efficiency, latency | `bench/run_bench.py`, `bench/analyze.py`, `frontend/src/lib/analyze.js` | `tests/test_analyze.py`, `frontend/test/analyze.test.js` | verified-cpu; needs-gpu |
| R11 | §6 Metrics: memory per GPU, communication time fraction, pipeline bubble percent | `bench/run_bench.py`, `pp/pipeline.py` | `tests/test_pipeline_timeline.py`, `tests/test_bench_smoke.py` | verified-cpu; needs-gpu |
| R12 | §2 "metrics collected per stage" | `bench/run_bench.py`, `frontend/src/components/Stages.jsx` | `tests/test_pipeline_timeline.py`, `frontend/test/analyze.test.js` | verified-cpu |
| R13 | §9 Done: outputs match single-GPU | `tests/workers.py`, `tests/workers_llama.py`, `tests/workers_gpu.py` | `tests/test_models_equivalence.py`, `tests/test_gpu_nccl.py` | verified-cpu; GPU: needs-gpu |
| R14 | §9 Done: scaling curves for TP, PP and combinations | `bench/analyze.py`, `frontend/src/components/Charts.jsx` | `frontend/scripts/ssr-smoke.mjs` | tooling verified-cpu; needs-gpu |
| R15 | §9 Done: comparison with a library | `bench/compare_deepspeed.py`, `bench/compare_vllm.py` | none executed | untested; needs-gpu |
| R16 | §9 Done: communication analysis | `bench/comm_microbench.py`, `bench/analyze_comm.py`, `frontend/src/components/CommCharts.jsx` | `tests/test_bench_smoke.py` | tooling verified-cpu; needs-gpu |
| R17 | §10 Deliverables: code, benchmark data and plots, interconnect analysis, report and demo | `bench/make_report.py`, `frontend/src/lib/report.js`, `scripts/demo.py` | `frontend/test/analyze.test.js`, `tests/test_run_all_rehearsal.py` | tooling verified-cpu; data and report: needs-gpu |
| R18 | §11 Verify numerical equivalence with the single-GPU model | `tests/workers.py`, `tests/workers_gpu.py` | `tests/test_models_equivalence.py` | verified-cpu; GPU: needs-gpu |
| R19 | §11 Record topology, driver, NCCL and library versions | `common/envinfo.py`, `server/readiness.py` | `tests/test_bench_smoke.py`, `tests/test_readiness.py` | verified-cpu |
| R20 | §11 Report real numbers; near-linear scaling is rarely achieved | `frontend/src/lib/analyze.js`, `frontend/src/lib/report.js` | `frontend/test/analyze.test.js` | verified-cpu (the dashboard cannot present CPU data as GPU evidence) |
| R21 | §11 Hardware access is the main risk: secure it in week 1; check topology | `server/readiness.py`, `launchers/week1_baseline.sh`, `docs/gpu_day.md` | `tests/test_readiness.py` | verified-cpu; hardware: needs-gpu |
| R22 | p.3 Method: warm up, fix seeds, same workload for every system, keep raw logs and configs | `bench/run_bench.py`, `common/utils.py` | `tests/test_bench_smoke.py` | verified-cpu |
| R23 | p.3 Method: compare against the strong existing tool and say where you win or lose | `bench/compare_deepspeed.py`, `bench/compare_vllm.py`, `bench/analyze.py` | none executed | untested; needs-gpu |
| R24 | §7 Suggested repository structure | `tp/layers.py`, `pp/pipeline.py`, `models/config.py`, `launchers/serve.sh`, `bench/run_bench.py`, `results/.gitkeep`, `tests/conftest.py`, `docs/architecture.md` | `tests/test_traceability.py` | verified-cpu |
| R25 | §1 Premise: a model that does not fit on one GPU (and §6 memory per GPU): check it BEFORE renting GPUs | `bench/plan.py`, `server/app.py`, `frontend/src/components/Planner.jsx` | `tests/test_plan.py`, `tests/test_server.py` | verified-cpu (weight bytes equal the real modules exactly; activations/CUDA context are not counted) |
| R26 | Hands-free operation: "we just need the GPU access" (user requirement; automates PDF §8 weeks 1, 7-9) | `bench/autopilot.py`, `launchers/autopilot.sh`, `models/make_checkpoint.py`, `frontend/src/components/Autopilot.jsx`, `docs/autopilot.md` | `tests/test_autopilot.py`, `tests/test_make_checkpoint.py` | verified-cpu (real end-to-end CPU rehearsal); GPU: needs-gpu |
| R27 | Dashboard styling and animations (user requirement) | `frontend/src/styles.css`, `frontend/src/lib/motion.js`, `frontend/src/components/Kpis.jsx` | `tests/test_frontend_motion.py`, `frontend/test/autopilot.test.js` | verified-cpu (Firefox only) |

## What the matrix says in one line
Every requirement has code; the logic of R1–R3, R5, R9–R13, R18–R22 is verified on CPU; everything marked **needs-gpu** has produced no measurement yet,
and R4, R15, R23 (library comparisons) have not been executed at all.
