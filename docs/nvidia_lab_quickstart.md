# NVIDIA Lab: three-hour run guide

Project repository: <https://github.com/Jat-in32006/Multi-GPU-Parallel-Inference>

This guide is for a Linux GPU instance or lab machine accessed with credentials supplied by the college. The exact NVIDIA Lab login page, instance creation steps, and credential format depend on the college; get those from the lab staff. Do not put credentials, access tokens, or model tokens in Git or terminal screenshots.

## Before the reservation

Ask the lab contact for the connection method (portal, SSH, or both), Linux image, instance GPU type/count, CUDA-ready PyTorch availability, internet access, persistent storage, and how to stop/release the instance. When choosing compute, select **one instance with 2 or 4 GPUs attached** (or the largest single-node GPU count the lab allows). Do not request four separate one-GPU instances: these launch commands use one machine with `torchrun --standalone`, and do not configure communication across separate machines. If the portal offers a GPU-count or multi-GPU option, set it to 4 if available; otherwise choose 2. If the portal only offers one GPU per instance, ask the lab staff whether a multi-GPU single-node allocation is available before booking. If possible, create the instance, clone the repository, and install dependencies before the three-hour measurement slot. First-time package downloads or a cold instance can consume a substantial part of the slot.

The project has already been run on Kaggle with two Tesla T4 GPUs. The NVIDIA Lab is a separate machine: record its actual GPU model, driver, CUDA/PyTorch versions, GPU count, and interconnect. Do not describe its results as Kaggle results or assume it has NVLink.

## 1. Connect and check the machine (first 10–15 minutes)

Use the college-provided portal/SSH instructions. On the Linux machine:

```bash
nvidia-smi
nvidia-smi --list-gpus
nvidia-smi topo -m
```

Count the GPUs listed: each `GPU n:` line is one GPU assigned to this machine. Note its model and memory, check that other jobs are not using most of the memory, and save the topology output. `NV*` entries indicate NVLink; entries such as `PHB`, `PIX`, or `SYS` indicate PCIe paths. Use the benchmark path for the number visible on this same machine. With exactly one GPU, use the **single-GPU baseline** below and do not run multi-GPU correctness, communication, or TP/PP configurations. If one GPU appears unexpectedly, confirm the allocation before continuing.

## 2. Get the code and verify CUDA PyTorch

If not already cloned:

```bash
git clone https://github.com/Jat-in32006/Multi-GPU-Parallel-Inference.git
cd Multi-GPU-Parallel-Inference
```

Check what Python sees before installing anything:

```bash
python3 - <<'PY'
import torch
print('PyTorch:', torch.__version__)
print('PyTorch CUDA build:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
print('Visible GPUs:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1), 'GiB')
PY
```

If the image already has CUDA-enabled PyTorch, make a virtual environment that can see it only if the image documentation supports that workflow; otherwise follow the lab image's Python environment instructions. If PyTorch is absent or `torch.version.cuda` is `None`, install a CUDA build compatible with the installed driver using the official PyTorch selector or ask the lab administrator. **Do not install CPU-only PyTorch or blindly replace the lab's CUDA/PyTorch stack.**

Then install the project dependencies and check readiness:

```bash
python3 -m pip install -r requirements.txt -r requirements-server.txt
python3 -m pip install pytest
python3 -m server.readiness
```

The dashboard is optional; the commands below do not require it. A readiness failure about CUDA, NCCL, or visible devices should be resolved before benchmarking. If internet access is disabled, dependencies and any model files must be staged in advance.

## 3. Run the GPU correctness gate (about 15–30 minutes; 2+ GPUs only)

Run this gate only when at least two GPUs are visible. With a one-GPU allocation, skip it and record that multi-GPU correctness could not be measured; continue to the single-GPU baseline in section 4.

```bash
python3 -m pytest tests/test_gpu_nccl.py -q -rs
```

Save the complete output. This checks GPU/NCCL equivalence and is the gate before reporting performance. Some cases are skipped when the allocated GPU count or GPU dtype support is insufficient. If a test fails, save the error and environment output; do not treat performance numbers from a failing implementation as valid. The GPU path is marked unverified by the project authors, so allow time for first-contact issues.

## 4. Run a compact, repeatable benchmark

The project ships random-weight Llama-shaped presets, so this run does not require downloading a gated Hugging Face model. Start with the small `llama-1b` shape and fp16 for widest GPU compatibility. Create a unique result directory for this lab session so it cannot overwrite an earlier run:

```bash
RUN_DIR="results/nvidia_lab/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
python3 scripts/record_env.py > "$RUN_DIR/env.json"
nvidia-smi | tee "$RUN_DIR/nvidia-smi.txt"
nvidia-smi topo -m | tee "$RUN_DIR/topology.txt"
```

For **one visible GPU**, run a single-GPU baseline only. This records useful performance on the allocated L40S, but it does not measure multi-GPU speedup or validate GPU-to-GPU communication:

```bash
python3 -m server.readiness 2>&1 | tee "$RUN_DIR/readiness.txt"
python3 bench/sweep.py --gpus 1 --arch llama --preset llama-1b \
  --tp 1 --pp 1 --micro 1 --batch 1 --seq 128 --new-tokens 0 8 \
  --dtype fp16 --iters 3 --label nvidia-lab-1gpu \
  --out "$RUN_DIR/raw.jsonl"
python3 bench/analyze.py "$RUN_DIR/raw.jsonl" --out "$RUN_DIR/plots"
```

For **two visible GPUs**, run a compact TP/PP grid:

```bash
python3 bench/sweep.py --gpus 2 --arch llama --preset llama-1b \
  --tp 1 2 --pp 1 2 --micro 1 2 --batch 4 --seq 128 --new-tokens 0 8 \
  --dtype fp16 --iters 3 --scatter both --label nvidia-lab \
  --out "$RUN_DIR/raw.jsonl"
```

For **four visible GPUs**, use:

```bash
python3 bench/sweep.py --gpus 4 --arch llama --preset llama-1b \
  --tp 1 2 4 --pp 1 2 --micro 1 2 --batch 4 --seq 128 --new-tokens 0 8 \
  --dtype fp16 --iters 3 --scatter both --label nvidia-lab \
  --out "$RUN_DIR/raw.jsonl"
```

These commands compare a single-GPU baseline with the configurations that fit the GPU allocation, with short prefill/generation workloads. They are a time-bounded sample, not the full parameter sweep in `docs/runbook.md`. If they finish early and remain stable, increase `--iters` to 5 or add larger sequence/batch values. If memory is tight, lower `--batch 4` to `--batch 1` and/or use `--seq 64`.

Analyze the raw benchmark data:

```bash
python3 bench/analyze.py "$RUN_DIR/raw.jsonl" --out "$RUN_DIR/plots"
```

If time remains, run the interconnect microbenchmark and preserve its records separately:

```bash
python3 -m torch.distributed.run --standalone --nproc_per_node=2 \
  bench/comm_microbench.py --label nvidia-lab-all2 \
  --out "$RUN_DIR/comm.jsonl"
```

Change `--nproc_per_node=2` to `4` only when four GPUs are allocated. To compare NVLink with PCIe, the topology must actually expose both link types; select GPU pairs based on `nvidia-smi topo -m` and run the same microbenchmark for each pair. A machine with only one link type cannot establish an NVLink-versus-PCIe comparison.

## Three-hour time budget

| Elapsed time | Work |
|---|---|
| 0:00–0:15 | Log in, inspect GPU count/model/memory/topology, check for competing jobs |
| 0:15–0:45 | Clone or update code, verify CUDA PyTorch, install/check dependencies, readiness |
| 0:45–1:15 | GPU/NCCL correctness tests; record failures/skips |
| 1:15–2:30 | Compact benchmark grid; prioritize obtaining valid raw records |
| 2:30–2:50 | Analyze results, run communication test if possible, capture logs |
| 2:50–3:00 | Copy results off the instance and release/stop it using the lab instructions |

Package installation can run over this budget; pre-stage the environment if possible. Do not start the full `launchers/autopilot.sh` or default `bench/run_all.py` sweep during a first three-hour slot: the autopilot and full GPU path are documented as untested on GPUs, and the default programme launches many configurations and optional stages. After a successful compact run, reserve a longer session for the full sweep, DeepSpeed/vLLM comparisons, or profiling.

## Preserve and report results

Keep the complete session log and all of `results/nvidia_lab/`, especially `raw.jsonl`, `plots/`, `topology.txt`, and the environment record. Before ending the session, copy the directory to persistent college storage or download it from the instance. Do not rely on an ephemeral cloud disk. In the report, include GPU model/count/memory, driver, PyTorch/CUDA, NCCL, topology, dtype, workload, skipped/failed cases, and the exact commands. Report only measurements that completed successfully; note the limited sweep and any failures.

Optional full-project instructions are in [`runbook.md`](runbook.md) and [`gpu_day.md`](gpu_day.md). The current measured Kaggle environment and its limits are described in [`environment.md`](environment.md) and [`report.md`](report.md).
