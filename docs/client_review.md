# Client / mentor review pack (current state)

## What the project is
Run a model too large for one GPU by splitting it across GPUs two ways: **tensor parallelism** (each layer's matrices are divided, with an all-reduce
per layer) and **pipeline parallelism** (layers on different GPUs, micro-batches streamed through). We implement both from scratch in PyTorch + NCCL,
combine them (TP × PP), verify outputs match a single-GPU run, compare with DeepSpeed-Inference and vLLM, and measure scaling, memory per GPU,
communication cost and the pipeline bubble across interconnects. Source: the Getting Started Guide, Project 4 (pp. 10–11).

## Where we are (honest summary)
- **Done and verified on CPU** (gloo): all parallel code, equivalence with a plain single-GPU model and with Hugging Face Llama/Qwen2, KV-cache generation,
  pipeline micro-batching with per-stage metrics and a measured timeline, the whole benchmark programme (rehearsed end to end), analysis, dashboard, report builder.
- **Not done: anything that needs GPUs.** No GPU measurement exists. NCCL paths, the DeepSpeed/vLLM comparison scripts and the Nsight launcher have never run.
- Requirement-by-requirement status with the code and test for each: `docs/traceability.md`. Week-by-week: `docs/week-by-week.md`.

## What we need from you (these decide the remaining work; see `docs/decisions.md`)
1. **GPU access**: which machine, how many GPUs, which type, NVLink or PCIe, and when. (Hardware is the PDF's stated main risk.)
2. **Model**: which model or size range, and its licence. The guide suggests 0.5–3B models for development but the project assumes a model that does not fit one GPU.
   The memory planner (`bench/plan.py`) shows which sizes fit which GPUs.
3. **Scope**: must pipeline scheduling be written by us (our current assumption) or may `torch.distributed.pipelining` be used? Is generation with a KV cache in scope?
4. **Acceptance**: tolerance for "outputs match single-GPU" (we use exact greedy-token equality in fp32; fp16/bf16 tolerances are placeholders), and what "good throughput scaling" means.
5. **Budget** for rented GPU time (a full programme run is one command; the dry run lists every step).
6. **Evaluation criteria and demo format.**

## Risks
Hardware access (main). First-contact failures on the never-run GPU paths (budget time for them). Library version drift (DeepSpeed, vLLM, PyTorch pipelining is alpha).
Model/GPU mismatch (a model that fits one GPU weakens the premise; one that needs more GPUs than available blocks it). An interconnect conclusion only holds for the machine it was measured on.

## Provisional scope (to confirm)
Subject to the answers above, deliver: tensor- and pipeline-parallel inference in PyTorch + NCCL following the guide's stages, equivalence with single-GPU, a
DeepSpeed-Inference / vLLM TP comparison, and measured scaling, memory per GPU, communication fraction and pipeline bubble for the configurations the available
hardware supports, with a technical report and demo.
