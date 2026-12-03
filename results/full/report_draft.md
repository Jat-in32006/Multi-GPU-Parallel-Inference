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
- Models/presets: ['llama-1b', 'llama-8b']

## 2. Correctness

TODO: paste `pytest` output (CPU/gloo and GPU/NCCL) and the tolerance agreed with the mentor (decision D7).

## 3. Results

| workload | system | GPUs | tokens/s | scaling eff. | latency mean (s) | comm frac | bubble measured / theory | max weights/GPU (GB) | peak mem/GPU (GB) |
|---|---|---|---|---|---|---|---|---|---|
| llama-1b b1 s256 prefill fp16 | single-GPU HF | 1 | 4931.6 | 1.00 | 0.0519 | 0.00 | n/a | 2.47 | 2.51 |
| llama-1b b1 s256 prefill fp16 | TP1xPP2 m=1 | 2 | 5847.0 | 0.59 | 0.0438 | 0.25 | 0.26 / 0.50 | 1.50 | 1.53 |
| llama-1b b1 s256 prefill fp16 | TP2xPP1 | 2 | 6825.4 | 0.69 | 0.0375 | 0.29 | n/a | 1.76 | 1.78 |
| llama-1b b4 s256 prefill fp16 | single-GPU HF | 1 | 5363.0 | 1.00 | 0.1909 | 0.00 | n/a | 2.47 | 2.61 |
| llama-1b b4 s256 prefill fp16 | TP1xPP2 m=4 | 2 | 11305.3 | 1.05 | 0.0906 | 0.09 | 0.09 / 0.20 | 1.50 | 1.53 |
| llama-1b b4 s256 prefill fp16 | TP2xPP1 | 2 | 9330.9 | 0.87 | 0.1097 | 0.31 | n/a | 1.76 | 1.78 |
| llama-1b b8 s128 prefill fp16 | single-GPU HF | 1 | 5930.3 | 1.00 | 0.1727 | 0.00 | n/a | 2.47 | 2.58 |
| llama-1b b8 s128 prefill fp16 | TP1xPP2 m=8 | 2 | 9285.9 | 0.78 | 0.1103 | 0.05 | 0.06 / 0.11 | 1.50 | 1.52 |
| llama-1b b8 s128 prefill fp16 | TP2xPP1 | 2 | 4969.6 | 0.42 | 0.2061 | 0.24 | n/a | 1.76 | 1.78 |
| llama-1b b8 s256 prefill fp16 | TP1xPP1 | 1 | 7126.2 | 1.18 | 0.2874 | 0.00 | n/a | 3.00 | 3.18 |
| llama-1b b8 s256 prefill fp16 | single-GPU HF | 1 | 6031.3 | 1.00 | 0.3396 | 0.00 | n/a | 2.47 | 2.75 |
| llama-1b b8 s256 prefill fp16 | TP1xPP2 m=4 | 2 | 12494.3 | 1.04 | 0.1639 | 0.17 | 0.19 / 0.20 | 1.50 | 1.56 |
| llama-1b b8 s256 prefill fp16 | TP2xPP1 | 2 | 11697.7 | 0.97 | 0.1751 | 0.39 | n/a | 1.76 | 1.87 |
| llama-1b b8 s256 16 new tokens fp16 | TP1xPP1 | 1 | 204.1 | 1.16 | 0.6271 | 0.00 | n/a | 3.00 | 3.24 |
| llama-1b b8 s256 16 new tokens fp16 | single-GPU HF | 1 | 175.9 | 1.00 | 0.7278 | 0.00 | n/a | 2.47 | 2.81 |
| llama-1b b8 s256 16 new tokens fp16 | TP1xPP2 m=1 | 2 | 253.1 | 0.72 | 0.5057 | 0.50 | 0.24 / 0.50 | 1.50 | 1.72 |
| llama-1b b8 s256 16 new tokens fp16 | TP2xPP1 | 2 | 218.8 | 0.62 | 0.5851 | 0.22 | n/a | 1.76 | 1.91 |
| llama-1b b8 s512 prefill fp16 | single-GPU HF | 1 | 4654.9 | 1.00 | 0.8799 | 0.00 | n/a | 2.47 | 3.31 |
| llama-1b b8 s512 prefill fp16 | TP1xPP2 m=8 | 2 | 11998.5 | 1.29 | 0.3414 | 0.06 | 0.10 / 0.11 | 1.50 | 1.56 |
| llama-1b b8 s512 prefill fp16 | TP2xPP1 | 2 | 10511.4 | 1.13 | 0.3897 | 0.35 | n/a | 1.76 | 1.80 |
| llama-8b b4 s128 8 new tokens fp16 | TP1xPP2 m=4 | 2 | 15.2 | n/a | 2.1013 | 0.27 | 0.13 / 0.20 | 8.03 | 8.10 |
| llama-8b b4 s128 8 new tokens fp16 | TP2xPP1 | 2 | 49.4 | n/a | 0.6481 | 0.18 | n/a | 8.56 | 8.65 |


![allreduce.png](plots/allreduce.png)
![bubble.png](plots/bubble.png)
![comm_mem_llama-1b_1_256_0_fp16_programme.png](plots/comm_mem_llama-1b_1_256_0_fp16_programme.png)
![comm_mem_llama-1b_4_256_0_fp16_programme.png](plots/comm_mem_llama-1b_4_256_0_fp16_programme.png)
![comm_mem_llama-1b_8_128_0_fp16_programme.png](plots/comm_mem_llama-1b_8_128_0_fp16_programme.png)
![comm_mem_llama-1b_8_256_0_fp16_programme.png](plots/comm_mem_llama-1b_8_256_0_fp16_programme.png)
![comm_mem_llama-1b_8_256_16_fp16_programme.png](plots/comm_mem_llama-1b_8_256_16_fp16_programme.png)
![comm_mem_llama-1b_8_512_0_fp16_programme.png](plots/comm_mem_llama-1b_8_512_0_fp16_programme.png)
![comm_mem_llama-8b_4_128_8_fp16_nofit.png](plots/comm_mem_llama-8b_4_128_8_fp16_nofit.png)
![p2p_matrix_all2.png](plots/p2p_matrix_all2.png)
![scaling_llama-1b_1_256_0_fp16_programme.png](plots/scaling_llama-1b_1_256_0_fp16_programme.png)
![scaling_llama-1b_4_256_0_fp16_programme.png](plots/scaling_llama-1b_4_256_0_fp16_programme.png)
![scaling_llama-1b_8_128_0_fp16_programme.png](plots/scaling_llama-1b_8_128_0_fp16_programme.png)
![scaling_llama-1b_8_256_0_fp16_programme.png](plots/scaling_llama-1b_8_256_0_fp16_programme.png)
![scaling_llama-1b_8_256_16_fp16_programme.png](plots/scaling_llama-1b_8_256_16_fp16_programme.png)
![scaling_llama-1b_8_512_0_fp16_programme.png](plots/scaling_llama-1b_8_512_0_fp16_programme.png)
![scaling_llama-8b_4_128_8_fp16_nofit.png](plots/scaling_llama-8b_4_128_8_fp16_nofit.png)

## 4. Checks the draft could make automatically

- Single-GPU baseline present: yes
- Pipeline bubble measured: yes
- Library comparisons present: no
- Interconnect microbenchmark present: yes (1 runs)

- comm microbench `all2`: all-reduce bus bandwidth at largest size 4.0 GB/s, smallest-size latency 62 us

## 5. Analysis (human-written)

TODO: which TP/PP combination wins on each interconnect and why, supported ONLY by the tables/plots above;
state honestly where DeepSpeed/vLLM win; explain the measured pipeline bubble vs the theoretical value;
note near-linear scaling is rarely achieved (PDF s11) and report the real numbers.

## 6. Limitations

See docs/architecture.md (known limitations) and docs/decisions.md.
