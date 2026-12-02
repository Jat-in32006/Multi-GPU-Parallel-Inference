# Autopilot summary

- mode: **rehearsal**, state: **done**
- hardware: 2 x 1.0 GiB (CPU rehearsal (2 gloo processes, tiny model))

## Decisions and why

- 2 GPU(s) x 1.0 GiB; dtype fp32 (rehearsal).
- scaling tier: llama-tiny (0.20M) is the largest candidate that fits ONE GPU (0.0008 GiB of 1): a single-GPU baseline exists, so scaling efficiency can be computed.
- library comparison skipped: neither DeepSpeed nor vLLM is installed (see requirements-gpu.txt).
- interconnect comparison pairs: none (all GPU pairs use the same link class, or topology unavailable).

## Stages

| stage | state | detail |
|---|---|---|
| Check hardware | done | 2 GPU(s), 1.0 GiB each [CPU rehearsal (2 gloo processes, tiny model)] |
| Decide what to run | done | fp32, 2 GPUs; scaling=llama-tiny; premise=- |
| Generate model weights | skipped | not needed: no library comparison planned and no external model |
| GPU correctness tests | done | rehearsal gate (CPU tensor-parallel layer tests) passed |
| Scaling programme (model fits one GPU) | done | results in E:\Multi-GPU-Parallel-Inference\extracted\Multi-GPU-Parallel-Inference\results\autopilot\scaling |
| Premise programme (model needs several GPUs) | skipped | no model qualifies for this tier on this hardware (see decisions) |
| Write summary | done | AUTOPILOT_SUMMARY.md |

## Planned/executed commands

    C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe -m pytest -q -x -p no:cacheprovider E:\Multi-GPU-Parallel-Inference\extracted\Multi-GPU-Parallel-Inference\tests\test_tp_layers.py
    C:\Users\ASUS\AppData\Local\Programs\Python\Python312\python.exe E:\Multi-GPU-Parallel-Inference\extracted\Multi-GPU-Parallel-Inference\bench\run_all.py --gpus 2 --arch llama --dtype fp32 --batch 4 --seq 8 --new-tokens 4 --micro 1 2 --batch-sweep 2 --seq-sweep 16 --label scaling --out E:\Multi-GPU-Parallel-Inference\extracted\Multi-GPU-Parallel-Inference\results\autopilot\scaling --preset llama-tiny --backend gloo --skip env tests libs

## Results

- scaling: `E:\Multi-GPU-Parallel-Inference\extracted\Multi-GPU-Parallel-Inference\results\autopilot\scaling` (raw.jsonl, comm.jsonl, plots/, report_draft.md)

## What is NOT automatic

The written analysis and conclusions (dashboard -> Report tab) and the choice of a real, licensed model if the client names one.
