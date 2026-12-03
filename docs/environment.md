# Environment record (measured)

Captured by `scripts/record_env.py` on the machine that produced `results/`; raw copy in `results/full/env.json`.

| Item | Value |
|---|---|
| Machine | Kaggle notebook, accelerator "GPU T4 x2" |
| GPU model / count | 2 × NVIDIA Tesla T4, 15.0 GiB each reported, 14.56 GiB usable per process |
| Link between GPUs | `PHB` — through the PCIe host bridge. **No NVLink** on T4, so the NVLink-vs-PCIe study (R8) cannot be run on this hardware |
| `nvidia-smi topo -m` | `GPU0  X  PHB` / `GPU1 PHB  X` (CPU affinity 0-3, NUMA 0) |
| Driver | 580.178.04 |
| CUDA | 13.0 (torch build `2.11.0+cu130`) |
| NCCL | 2.28.9 |
| PyTorch | 2.11.0+cu130 |
| DeepSpeed | not installed (comparison not run) |
| vLLM | not installed (comparison not run) |
| OS / Python | Linux 6.18.55+ x86_64 (glibc 2.39), Python 3.13.16 |
| Dtype used | fp16 — T4 has no native bf16, so bf16 cases are deselected |
| Other packages | transformers 5.20.2, numpy 2.1.3 |

## Local CPU machine (for the gloo path and the tests)

Windows 11, Python 3.12, CPU-only: all correctness tests and the demo run here with the gloo backend
(`USE_LIBUV=0` is set in `common/parallel_state.py` because libuv is not usable for Windows spawn). No number from
this machine is performance evidence.
