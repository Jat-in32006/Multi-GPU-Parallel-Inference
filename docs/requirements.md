# Project 4 requirements (from the PDF)
Labels: **ESR** explicit source requirement | **REC** source recommendation | **UNS** unspecified

## Objective (p.10 s1) - ESR
Implement tensor parallelism and pipeline parallelism, and measure how they scale.
Research question: how do TP and PP trade communication cost, memory per GPU and throughput; which combination suits each interconnect?

## Build list (s3) - ESR, in order
1. Column-parallel and row-parallel linear layers from scratch, torch.distributed + NCCL
2. Tensor-parallel transformer block, then small full model; outputs must match single-GPU
3. Pipeline parallelism: stages + micro-batching; measure pipeline bubble
4. Run same model with DeepSpeed-Inference and vLLM tensor_parallel_size (check current docs)
5. Combine TP x PP and sweep configurations
6. Communication profiling: Nsight Systems or torch profiler

## Experiments (s5) - ESR
TP 1/2/4 | PP stages | TP x PP | micro-batch count | batch size and sequence length | NVLink vs PCIe | communication share of time

## Metrics (s6) - ESR
Throughput (tokens/s) and scaling efficiency | latency | memory per GPU | communication time fraction | pipeline bubble percent

## Baselines (s4)
Single GPU (if the model fits) | own TP | own PP | DeepSpeed-Inference / vLLM TP

## Schedule (s8)
1 hardware, topology, single-GPU baseline | 2 column/row layers | 3 TP block | 4 full TP model | 5 PP + micro-batching | 6 TP x PP | 7 DeepSpeed/vLLM comparison | 8 sweeps + comm profiling | 9 interconnect analysis | 10 report, demo

## Definition of done (s9) - ESR
Outputs match single-GPU | scaling curves for TP, PP, combos | comparison with a library | communication analysis

## Deliverables (s10) - ESR
Parallel inference code | benchmark data and plots | interconnect analysis | technical report and demo

## Rules (s11) and general method (p.3) - ESR
Report real scaling numbers | verify numerical equivalence | record topology, driver, NCCL, library versions | quality metric first | warm-up, fixed seeds | same model/hardware/workload | keep raw logs and configs

## Unspecified (UNS)
Model | GPU type/count | generation with KV cache vs forward only | workload (batch, seq lengths) | numerical tolerance and dtype | scaling target | whether p.3 serving metrics apply | build-vs-reuse for PP
