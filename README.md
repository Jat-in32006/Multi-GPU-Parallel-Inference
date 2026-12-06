# Multi-GPU-Parallel-Inference

**Team: your assignment is in [`docs/tasks/`](docs/tasks/README.md) — open the file with your name, follow it top to bottom, open a PR.**

Tensor and pipeline parallel inference for transformer models across multiple GPUs, built from scratch in PyTorch
with NCCL, with correctness tests against single-GPU, scaling benchmarks, communication profiling, and comparison
with DeepSpeed-Inference and vLLM. (AI Inference Optimization Track, Project 4; source of truth: the Getting Started
Guide, pp. 10-11.)

## Status (honest)
- Implemented and verified on CPU (gloo backend): TP layers, TP block/model, PP with micro-batching, TP x PP, KV-cache generation, all matching a plain single-GPU reference; a Llama/Qwen2-family model (GQA, RoPE, SwiGLU) loaded from real safetensors checkpoints and matching Hugging Face's logits and greedy tokens; scatter/gather pipeline optimisation; benchmark, sweep, microbenchmark, analysis and report tooling run end-to-end.
- Measured on real GPUs: 2 × Tesla T4 (Kaggle "GPU T4 x2"), driver 580.178.04, CUDA 13.0, NCCL 2.28.9, PyTorch 2.11.0+cu130, fp16, PCIe through the host bridge — no NVLink (`docs/environment.md`). `tests/test_gpu_nccl.py`: 4 passed (TP=2 and PP=2, fp32 and fp16), 6 skipped (need 4 GPUs), 5 bf16 cases deselected on T4. The whole programme ran: TP2/PP2 scaling, micro-batch/batch/sequence sweeps, communication microbenchmark, pipeline bubble, and the premise case — llama-8b (16.1 GB of fp16 weights) runs out of memory on one T4 and fits on two at 8.03–8.56 GB/GPU.
- Numbers and their analysis: `docs/report.md`. Raw records: `results/full/` and `results/autopilot/` (plus `results/full/kaggle_run.log`, the whole session stdout).
- Still not done: the NVLink half of the interconnect study (T4 has no NVLink), TP=4 and TP2×PP2 (the free tier gives 2 GPUs), and Nsight Systems profiling (needs profiling permission). The DeepSpeed/vLLM comparison is done (report §7).
- Remaining work split across the team: `docs/remaining-work-split.md`.
- Per-requirement status: `docs/traceability.md`.
- Open decisions (GPUs, model, scope, tolerance): `docs/decisions.md`. Per-week status: `docs/week-by-week.md`.

## Quick start (CPU, no GPU needed)
```bash
pip install -r requirements.txt
pytest tests -q               # several minutes: spawns 1-4 gloo processes per case
python scripts/demo.py        # TP=2 x PP=2 demo on 4 processes
```
## No GPU machine yet?
`notebooks/gpu_run_2gpu.ipynb` (Kaggle "GPU T4 x2" or any 2-GPU box) and `docs/get_gpus.md`.

## Dashboard (React + FastAPI)
`docs/dashboard.md`: load `raw.jsonl`/`comm.jsonl` (or the bundled real CPU sample), see scaling/communication/bubble/memory, and the PDF definition-of-done checklist computed from the data. `launchers/serve.sh` starts the backend; `cd frontend && npm install && npm run build`.

## Hands-free
`launchers/autopilot.sh` on a GPU machine does everything that can be automated (hardware check, what-fits decisions, correctness gate, benchmarks, analysis, live dashboard). Preview it for a machine you do not have: `launchers/autopilot.sh --assume 4x24:mixed --dry-run`. Details and limits: `docs/autopilot.md`.

## Status documents
`docs/traceability.md` (every PDF requirement → code → test → status; a test keeps it honest), `docs/client_review.md` (what to confirm with the client), `docs/decisions.md` (open decisions and our provisional assumptions), `docs/week-by-week.md`, `docs/remaining-work-split.md` (open work per person), `docs/credits.md` (who owns which path, and how authorship is proven).
Before renting GPUs: `python bench/plan.py --help` (or the dashboard's "Will it fit?" card) shows which model sizes fit which GPUs at which TP × PP.

## Day one with GPUs
`docs/gpu_day.md`: `launchers/setup_gpu_machine.sh` → dashboard Readiness tab → GPU tests → programme → report.

## NVIDIA Lab (three-hour slot)
Give the group [`docs/nvidia_lab_quickstart.md`](docs/nvidia_lab_quickstart.md): connection preflight, GPU/NCCL checks, compact two- or four-GPU run, and result handoff.

## On the GPU machine
`python bench/run_all.py --gpus N ...` runs the whole experiment programme; details in `docs/runbook.md`.

## Layout
`common/` process groups, collectives (instrumented), env record | `models/` reference GPT, Llama-family stage, HF loader, presets |
`tp/` column/row-parallel layers, TP block | `pp/` partition, pipeline runner | `bench/` benchmark, sweep, analysis, library comparisons |
`server/` FastAPI backend | `frontend/` React dashboard | `launchers/` | `tests/` | `docs/` (architecture, decisions, week-by-week, runbook, report template) | `results/`

## Team
| Name | GitHub | Owns |
|---|---|---|
| Anushka More |  | GPU runs: reproducibility (variance, decode sweep) + demo — `results/variance/`, `results/decode/`, `docs/demo.md` |
| Ashwin V S |  | GPU + planner: optimisation arms, planner calibration — `results/optim/`, `bench/plan.py` |
| Gauree Hatkar |  | GPU run + analysis: real-weight scaling, interconnect, limitation — `results/realmodel/`, `docs/interconnect-analysis.md` |
| Pranav Samal |  | Delivery: report, CI, client loop — `docs/report.md`, `.github/workflows/`, `docs/open-questions.md` |

Past measurement sessions are credited as joint (see `docs/credits.md`); the open work and its owners are in
`docs/remaining-work-split.md`, and each person's copy-paste task sheet is in `docs/tasks/`.

## Rules
PDF is the primary authority. Verify equivalence before benchmarking. Report real numbers; same model/hardware/workload for every system compared. No weights, tokens or credentials in Git.
