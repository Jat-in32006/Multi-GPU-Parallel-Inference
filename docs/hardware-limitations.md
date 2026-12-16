# Hardware limitations — closed for this project

This note records the hardware-gated results that could not be measured with the available allocation. It is a limitation of the completed study, not planned work. The one-time NVIDIA Lab allocation is over; the remaining free Kaggle allocation provides two Tesla T4 GPUs per session. No four-GPU or NVLink allocation is available for this project at this time.

## What remains unmeasured

- **Six NCCL correctness cases require four GPUs.** `pytest tests/test_gpu_nccl.py -q` reports six skips with “needs 4 GPUs” on the available two-GPU machine. These cover TP=4 and the 2×2 TP×PP configuration; they would establish correctness when four ranks are placed in one four-GPU process group.
- **TP=4 scaling** would add the four-way tensor-parallel point to the TP=1/2 scaling curves and show whether lower memory per rank offsets the extra collective cost.
- **TP=2×PP=2** would measure a four-GPU hybrid split, including how tensor collectives within stages interact with pipeline transfers between stages.
- **NVLink versus PCIe** cannot be measured on T4: the recorded pair is PHB/PCIe and has no NVLink. An NVLink-capable machine and matched tests would be required. The H100 figure in `docs/interconnect-analysis.md` is explicitly a projection, not a measurement.
- **Nsight Systems profiling** was not run because the available Kaggle environment does not provide the required profiling permission.

## Commands for a future suitably equipped machine

Run only if a four-GPU single-node allocation and profiling permission are actually supplied:

```bash
pytest tests/test_gpu_nccl.py -q
python bench/run_all.py --gpus 4 --arch llama --preset llama-1b --dtype fp16 --skip tests libs --out results/four_gpu
launchers/profile_nsys.sh 2 1
```

An interconnect comparison would also require an NVLink GPU pair and a PCIe pair, with the same `bench/comm_microbench.py` workload and environment recording on each pair. The existing runbook contains the corresponding `--gpu-sets` usage.

The planning estimate for collecting the four-GPU scaling grid is approximately **3 GPU-hours**, plus about **1 GPU-hour** for matched PCIe/NVLink communication runs. These are planning estimates only; no such run was performed and no performance values are inferred from them.

## Evidence and limits

The six skips are reported by the GPU NCCL test suite and summarized in `docs/report.md` and `docs/traceability.md`. The available hardware/topology records are in `results/full/env.json`, `results/realmodel/raw.jsonl`, and `results/realmodel/pcie.txt`. The later query captured a maximum PCIe Gen 3 x16 capability for each T4, but not the loaded link state during benchmarking. No hardware-ceiling utilization is reported.

