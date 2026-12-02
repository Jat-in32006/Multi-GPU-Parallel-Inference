# Getting GPUs for Weeks 1 and 7-10 (hardware access is the PDF's stated main risk)

Ask the client first (decision D1). If access is still not available, these are fallbacks. Availability, quotas and prices change:
check each provider's current page before relying on it.

| Option | What you get | What it can cover | What it cannot |
|---|---|---|---|
| Client-provided environment | Whatever they give | Everything, ideally incl. 4 GPUs and NVLink | Unknown until they answer |
| Kaggle notebook, accelerator "GPU T4 x2" (free; phone verification; internet toggle must be On; weekly GPU quota set by Kaggle and may vary, check your account page) | 2 x 16 GB GPUs in one machine | `notebooks/gpu_run_2gpu.ipynb`: NCCL tests, baselines, TP=2 / PP=2, memory per GPU, comm fraction, bubble, scatter, microbenchmark, an 8B-shape model that does not fit one GPU | TP=4, TPxPP, a real NVLink-vs-PCIe comparison (check `nvidia-smi topo -m` for the actual link), bf16 speed (T4 has no native bf16) |
| Rented multi-GPU cloud instance (hourly, any GPU cloud) | 2-8 GPUs, NVLink on some instance types | The whole programme: `python bench/run_all.py --gpus N ...` | Costs money: plan runs, use `--dry-run`, shut the instance down |
| Single free GPU (Colab etc.) | 1 GPU | Week 1 single-GPU baseline only | Any multi-GPU result |

Honesty rule: label every result with the machine it came from (the benchmark records GPUs, driver, NCCL and topology automatically).
Results from T4 x2 are valid for T4 x2 over whatever link it has; do not present them as NVLink or A100/H100 behaviour.
