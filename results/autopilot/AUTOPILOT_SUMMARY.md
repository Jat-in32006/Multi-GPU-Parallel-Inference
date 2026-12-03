# Autopilot summary

- mode: **gpu**, state: **done**
- hardware: 2 x 15.0 GiB (detected)

## Decisions and why

- 2 GPU(s) x 15.0 GiB; dtype fp16 (no native bf16: fp16).
- scaling tier: llama-3b (3.21B) is the largest candidate that fits ONE GPU (7.65 GiB of 15): a single-GPU baseline exists, so scaling efficiency can be computed.
- premise tier: llama-8b (8.03B) does NOT fit one GPU (16 GiB) but fits split across GPUs (best: TP1xPP2, 8.01 GiB per GPU): the project's premise, demonstrated.
- library comparison skipped: neither DeepSpeed nor vLLM is installed (see requirements-gpu.txt).
- interconnect comparison pairs: none (all GPU pairs use the same link class, or topology unavailable).

## Stages

| stage | state | detail |
|---|---|---|
| Check hardware | done | 2 GPU(s), 15.0 GiB each [detected] |
| Decide what to run | done | fp16, 2 GPUs; scaling=llama-3b; premise=llama-8b |
| Generate model weights | skipped | not needed: no library comparison planned and no external model |
| GPU correctness tests | done | GPU/NCCL equivalence tests passed |
| Scaling programme (model fits one GPU) | warn | 1 sub-step(s) failed and were skipped; first:  |
| Premise programme (model needs several GPUs) | warn | 1 sub-step(s) failed and were skipped; first:  |
| Write summary | done | AUTOPILOT_SUMMARY.md |

## Planned/executed commands

    /usr/bin/python3 -m pytest -q -x -p no:cacheprovider /kaggle/working/Multi-GPU-Parallel-Inference/tests/test_gpu_nccl.py
    /usr/bin/python3 /kaggle/working/Multi-GPU-Parallel-Inference/bench/run_all.py --gpus 2 --arch llama --dtype fp16 --batch 16 --seq 512 --new-tokens 32 --micro 1 2 4 8 --batch-sweep 1 4 16 64 --seq-sweep 128 512 2048 --label scaling --out /kaggle/working/Multi-GPU-Parallel-Inference/results/autopilot/scaling --preset llama-3b --skip env tests libs
    /usr/bin/python3 /kaggle/working/Multi-GPU-Parallel-Inference/bench/run_all.py --gpus 2 --arch llama --dtype fp16 --batch 16 --seq 512 --new-tokens 32 --micro 1 2 4 8 --batch-sweep 1 4 16 64 --seq-sweep 128 512 2048 --label premise --out /kaggle/working/Multi-GPU-Parallel-Inference/results/autopilot/premise --preset llama-8b --skip env tests libs baseline comm

## Results

- scaling: `/kaggle/working/Multi-GPU-Parallel-Inference/results/autopilot/scaling` (raw.jsonl, comm.jsonl, plots/, report_draft.md)
- premise: `/kaggle/working/Multi-GPU-Parallel-Inference/results/autopilot/premise` (raw.jsonl, comm.jsonl, plots/, report_draft.md)

## What is NOT automatic

The written analysis and conclusions (dashboard -> Report tab) and the choice of a real, licensed model if the client names one.
