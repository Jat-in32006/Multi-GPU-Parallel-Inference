# Technical report (DRAFT generated from measured data)

## 1. Setup

- GPUs: ['Tesla T4', 'Tesla T4'] (count 2), driver: 580.178.04
580.178.04
- CUDA (torch build): 13.0, NCCL: 2.28.9, packages: {'torch': '2.11.0+cu130', 'deepspeed': None, 'vllm': None, 'transformers': '5.20.2', 'numpy': '2.1.3'}
- Python 3.13.16, platform Linux-6.18.55+-x86_64-with-glibc2.39
- Topology (`nvidia-smi topo -m`):

```
[4mGPU0	GPU1	CPU Affinity	NUMA Affinity	GPU NUMA ID[0m
GPU0	 X 	PHB	0-3	0		N/A
GPU1	PHB	 X 	0-3	0		N/A

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks
```

- Systems measured: hf-single, own-parallel; records: 32
- Models/presets: ['llama-3b']

## 2. Correctness

TODO: paste `pytest` output (CPU/gloo and GPU/NCCL) and the tolerance agreed with the mentor (decision D7).

## 3. Results

| workload | system | GPUs | tokens/s | scaling eff. | latency mean (s) | comm frac | bubble measured / theory | max weights/GPU (GB) | peak mem/GPU (GB) |
|---|---|---|---|---|---|---|---|---|---|
| llama-3b b1 s512 prefill fp16 | single-GPU HF | 1 | 1726.4 | 1.00 | 0.2966 | 0.00 | n/a | 6.43 | 6.54 |
| llama-3b b1 s512 prefill fp16 | TP1xPP2 m=1 | 2 | 3268.2 | 0.95 | 0.1567 | 0.24 | 0.25 / 0.50 | 3.61 | 3.67 |
| llama-3b b1 s512 prefill fp16 | TP2xPP1 | 2 | 3802.0 | 1.10 | 0.1347 | 0.34 | n/a | 4.00 | 4.04 |
| llama-3b b4 s512 prefill fp16 | single-GPU HF | 1 | 1937.9 | 1.00 | 1.0568 | 0.00 | n/a | 6.43 | 6.84 |
| llama-3b b4 s512 prefill fp16 | TP1xPP2 m=4 | 2 | 3880.0 | 1.00 | 0.5278 | 0.12 | 0.15 / 0.20 | 3.61 | 3.68 |
| llama-3b b4 s512 prefill fp16 | TP2xPP1 | 2 | 3757.4 | 0.97 | 0.5451 | 0.34 | n/a | 4.00 | 4.05 |
| llama-3b b16 s128 prefill fp16 | single-GPU HF | 1 | 2325.6 | 1.00 | 0.8806 | 0.00 | n/a | 6.43 | 6.69 |
| llama-3b b16 s128 prefill fp16 | TP1xPP2 m=8 | 2 | 3850.7 | 0.83 | 0.5319 | 0.07 | 0.11 / 0.11 | 3.61 | 3.66 |
| llama-3b b16 s128 prefill fp16 | TP2xPP1 | 2 | 3609.9 | 0.78 | 0.5673 | 0.31 | n/a | 4.00 | 4.03 |
| llama-3b b16 s512 prefill fp16 | TP1xPP1 | 1 | 2274.3 | 1.05 | 3.6020 | 0.00 | n/a | 7.21 | 8.03 |
| llama-3b b16 s512 prefill fp16 | single-GPU HF | 1 | 2163.9 | 1.00 | 3.7858 | 0.00 | n/a | 6.43 | 8.05 |
| llama-3b b16 s512 prefill fp16 | TP1xPP2 m=4 | 2 | 4048.7 | 0.94 | 2.0233 | 0.19 | 0.19 / 0.20 | 3.61 | 3.86 |
| llama-3b b16 s512 prefill fp16 | TP2xPP1 | 2 | 3870.8 | 0.89 | 2.1164 | 0.37 | n/a | 4.00 | 4.08 |
| llama-3b b16 s512 32 new tokens fp16 | TP1xPP1 | 1 | 74.1 | 1.32 | 6.9107 | 0.00 | n/a | 7.21 | 8.97 |
| llama-3b b16 s512 32 new tokens fp16 | single-GPU HF | 1 | 55.9 | 1.00 | 9.1516 | 0.00 | n/a | 6.43 | 8.96 |
| llama-3b b16 s512 32 new tokens fp16 | TP1xPP2 m=2 | 2 | 99.6 | 0.89 | 5.1402 | 0.35 | 0.16 / 0.33 | 3.61 | 4.52 |
| llama-3b b16 s512 32 new tokens fp16 | TP2xPP1 | 2 | 132.4 | 1.18 | 3.8662 | 0.25 | n/a | 4.00 | 4.98 |
| llama-3b b16 s2048 prefill fp16 | TP1xPP2 m=8 | 2 | 3892.9 | n/a | 8.4174 | 0.06 | 0.07 / 0.11 | 3.61 | 4.20 |
| llama-3b b16 s2048 prefill fp16 | TP2xPP1 | 2 | 3609.2 | n/a | 9.0790 | 0.36 | n/a | 4.00 | 4.27 |
| llama-3b b64 s512 prefill fp16 | single-GPU HF | 1 | 1679.7 | 1.00 | 19.5078 | 0.00 | n/a | 6.43 | 12.88 |
| llama-3b b64 s512 prefill fp16 | TP1xPP2 m=8 | 2 | 4109.2 | 1.22 | 7.9744 | 0.05 | 0.08 / 0.11 | 3.61 | 4.20 |
| llama-3b b64 s512 prefill fp16 | TP2xPP1 | 2 | 3708.6 | 1.10 | 8.8357 | 0.37 | n/a | 4.00 | 4.28 |


![allreduce.png](plots/allreduce.png)
![bubble.png](plots/bubble.png)
![comm_mem_llama-3b_16_128_0_fp16_scaling.png](plots/comm_mem_llama-3b_16_128_0_fp16_scaling.png)
![comm_mem_llama-3b_16_2048_0_fp16_scaling.png](plots/comm_mem_llama-3b_16_2048_0_fp16_scaling.png)
![comm_mem_llama-3b_16_512_0_fp16_scaling.png](plots/comm_mem_llama-3b_16_512_0_fp16_scaling.png)
![comm_mem_llama-3b_16_512_32_fp16_scaling.png](plots/comm_mem_llama-3b_16_512_32_fp16_scaling.png)
![comm_mem_llama-3b_1_512_0_fp16_scaling.png](plots/comm_mem_llama-3b_1_512_0_fp16_scaling.png)
![comm_mem_llama-3b_4_512_0_fp16_scaling.png](plots/comm_mem_llama-3b_4_512_0_fp16_scaling.png)
![comm_mem_llama-3b_64_512_0_fp16_scaling.png](plots/comm_mem_llama-3b_64_512_0_fp16_scaling.png)
![p2p_matrix_all2.png](plots/p2p_matrix_all2.png)
![scaling_llama-3b_16_128_0_fp16_scaling.png](plots/scaling_llama-3b_16_128_0_fp16_scaling.png)
![scaling_llama-3b_16_2048_0_fp16_scaling.png](plots/scaling_llama-3b_16_2048_0_fp16_scaling.png)
![scaling_llama-3b_16_512_0_fp16_scaling.png](plots/scaling_llama-3b_16_512_0_fp16_scaling.png)
![scaling_llama-3b_16_512_32_fp16_scaling.png](plots/scaling_llama-3b_16_512_32_fp16_scaling.png)
![scaling_llama-3b_1_512_0_fp16_scaling.png](plots/scaling_llama-3b_1_512_0_fp16_scaling.png)
![scaling_llama-3b_4_512_0_fp16_scaling.png](plots/scaling_llama-3b_4_512_0_fp16_scaling.png)
![scaling_llama-3b_64_512_0_fp16_scaling.png](plots/scaling_llama-3b_64_512_0_fp16_scaling.png)

## 4. Checks the draft could make automatically

- Single-GPU baseline present: yes
- Pipeline bubble measured: yes
- Library comparisons present: no
- Interconnect microbenchmark present: yes (1 runs)

- comm microbench `all2`: all-reduce bus bandwidth at largest size 4.0 GB/s, smallest-size latency 59 us

## 5. Analysis (human-written)

TODO: which TP/PP combination wins on each interconnect and why, supported ONLY by the tables/plots above;
state honestly where DeepSpeed/vLLM win; explain the measured pipeline bubble vs the theoretical value;
note near-linear scaling is rarely achieved (PDF s11) and report the real numbers.

## 6. Limitations

See docs/architecture.md (known limitations) and docs/decisions.md.
