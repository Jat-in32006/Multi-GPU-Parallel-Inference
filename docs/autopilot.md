# Autopilot: the hands-free path

**Goal: once the code is on a GPU machine, one command does everything that can be automated, and the only thing you need is GPU access.**

```bash
launchers/autopilot.sh                       # detect -> decide -> correctness gate -> benchmarks -> analysis -> live dashboard on :8000
launchers/autopilot.sh --assume 4x24:mixed --dry-run     # preview what it WOULD do on a machine you do not have yet
python bench/autopilot.py --rehearsal        # the whole flow on CPU with a tiny model (proves the machinery, not performance)
docker run --gpus all -e AUTOPILOT=1 -e MGPU_TOKEN=... ...   # hands-free container (docker/Dockerfile); systemd unit in deploy/
```
Or press **Start autopilot** in the dashboard's Autopilot tab. The dashboard follows the run live, opens on that tab by itself when a run is in progress,
fills in the results as they appear, and shows a toast when it finishes.

## What it does, in order
| stage | what happens | if it goes wrong |
|---|---|---|
| Check hardware | `server/readiness.py`: CUDA GPUs, memory, native bf16, interconnect, installed libraries | no GPU: stops as **blocked**, "waiting for GPU access" (exit code 3) |
| Decide what to run | pure function of the hardware (`decide()`): dtype, GPU count, model shapes, batch/sequence, sweeps, link pairs; uses the memory planner | nothing fits even split across all GPUs: blocked with the reason |
| Generate model weights | only if DeepSpeed/vLLM are installed: random-weight Hugging Face checkpoint of the chosen shape (`models/make_checkpoint.py`) so ours, HF, DeepSpeed and vLLM load the *same* model | skipped (with a note) if the disk is too small |
| GPU correctness tests | `tests/test_gpu_nccl.py` (outputs equal single-GPU, NCCL, fp32/fp16/bf16) | **gate**: on failure the benchmarks are NOT run (exit code 4) |
| Scaling programme | `bench/run_all.py` with the largest model that **fits one GPU**: single-GPU baseline, TP × PP × micro-batch grid, sweeps, interconnect microbenchmark, library comparison, plots, draft report | failed sub-steps are logged and skipped; the stage shows a warning |
| Premise programme | same with the smallest model that does **not** fit one GPU but fits across the GPUs (the project's premise); no single-GPU baseline | a failing tier does not stop the other |
| Summary | `AUTOPILOT_SUMMARY.md`: what was decided and why, what ran, what failed, where the results are | |

Status is written continuously to `results/autopilot/status.json`. `--resume` continues after a crash or reboot; a fresh run first moves earlier results into a hidden `.archive-*` folder so old
and new data never mix. `--model-path DIR` uses a real local checkpoint (Llama/Qwen2 family) instead of generated random weights.

## What it decides (computed by the decision engine; `tests/test_autopilot.py` pins several rows)
| Machine (GPUs × GiB : link) | dtype | Scaling tier (fits one GPU, so a baseline exists) | Premise tier (does not fit one GPU) | Link pairs compared |
|---|---|---|---|---|
| 2x16:pcie | fp16 | llama-3b (batch 16) | llama-8b → best TP1×PP2, 8.0 GiB/GPU | – |
| 2x24:nvlink | bf16 | llama-8b (batch 16) | llama-13b → best TP1×PP2, 15.4 GiB/GPU | – |
| 4x24:mixed | bf16 | llama-8b (batch 16) | llama-13b → best TP1×PP4, 7.9 GiB/GPU | 0,1;0,2 |
| 4x40:nvlink | bf16 | llama-13b (batch 8) | llama-34b → best TP1×PP4, 16.4 GiB/GPU | – |
| 4x80:nvlink | bf16 | llama-13b (batch 16) | llama-34b → best TP1×PP4, 16.4 GiB/GPU | – |
| 8x80:nvlink | bf16 | llama-13b (batch 16) | llama-34b → best TP1×PP8, 8.4 GiB/GPU | – |
| 2x6:pcie | fp16 | llama-1b (batch 16) | llama-3b → best TP1×PP2, 3.8 GiB/GPU | – |
| 2x3:pcie | fp16 | none | llama-1b → best TP1×PP2, 1.5 GiB/GPU | – |
| 2x1:pcie | – | **blocked:** no candidate model fits 2 x 1 GiB even split across all GPUs with 25% headroom | – | – |
| 1x80:pcie | – | **blocked:** needs at least 2 GPUs in one machine | – | – |

Assumptions baked in (all adjustable): 25% memory headroom for activations/CUDA context (`--headroom`), bf16 only where natively supported, candidate shapes = public sizes of
1B/3B/8B/13B/34B/70B Llama-family models with **random weights** (outputs are noise; the benchmarks only need the shape). The planner's weight/KV arithmetic is exact, the headroom is a guess to
revisit after the first real run.

## What is NOT automatic
- **The written analysis and conclusions**: the Report tab fills in the facts; you write the interpretation from the real numbers.
- **Choosing a real, licensed model** if the client names one (pass `--model-path`).
- **Installing the CUDA build of PyTorch** for an unknown driver (every GPU image already has it).

## Honest limits
Verified on CPU only: the decision engine on many hypothetical machines, the whole stage flow with a fake runner (gate, failure, resume, blocking, archiving, disk guard), and a **real end-to-end
CPU rehearsal** (`tests/test_autopilot.py`) including the live dashboard following it. Never run on GPUs: the NCCL tests it gates on, the DeepSpeed/vLLM stage, and `launchers/autopilot.sh`
itself. Expect small first-contact fixes; the status page and `results/autopilot/autopilot.log` show exactly where it stopped.
