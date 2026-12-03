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

- Systems measured: own-parallel; records: 24
- Models/presets: ['llama-8b']

## 2. Correctness

TODO: paste `pytest` output (CPU/gloo and GPU/NCCL) and the tolerance agreed with the mentor (decision D7).

## 3. Results

| workload | system | GPUs | tokens/s | scaling eff. | latency mean (s) | comm frac | bubble measured / theory | max weights/GPU (GB) | peak mem/GPU (GB) |
|---|---|---|---|---|---|---|---|---|---|
| llama-8b b1 s512 prefill fp16 | TP1xPP2 m=1 | 2 | 1243.6 | n/a | 0.4117 | 0.24 | 0.24 / 0.50 | 8.03 | 8.12 |
| llama-8b b1 s512 prefill fp16 | TP2xPP1 | 2 | 2020.8 | n/a | 0.2534 | 0.29 | n/a | 8.56 | 8.61 |
| llama-8b b4 s512 prefill fp16 | TP1xPP2 m=4 | 2 | 1697.8 | n/a | 1.2063 | 0.09 | 0.10 / 0.20 | 8.03 | 8.13 |
| llama-8b b4 s512 prefill fp16 | TP2xPP1 | 2 | 1926.1 | n/a | 1.0633 | 0.30 | n/a | 8.56 | 8.61 |
| llama-8b b16 s128 prefill fp16 | TP1xPP2 m=8 | 2 | 1578.4 | n/a | 1.2975 | 0.05 | 0.11 / 0.11 | 8.03 | 8.09 |
| llama-8b b16 s128 prefill fp16 | TP2xPP1 | 2 | 1660.7 | n/a | 1.2332 | 0.27 | n/a | 8.56 | 8.59 |
| llama-8b b16 s512 prefill fp16 | TP1xPP2 m=8 | 2 | 1644.9 | n/a | 4.9804 | 0.05 | 0.10 / 0.11 | 8.03 | 8.25 |
| llama-8b b16 s512 prefill fp16 | TP2xPP1 | 2 | 1896.2 | n/a | 4.3203 | 0.28 | n/a | 8.56 | 9.32 |
| llama-8b b16 s512 32 new tokens fp16 | TP1xPP2 m=2 | 2 | 46.7 | n/a | 10.9727 | 0.34 | 0.16 / 0.33 | 8.03 | 9.23 |
| llama-8b b16 s512 32 new tokens fp16 | TP2xPP1 | 2 | 70.4 | n/a | 7.2712 | 0.20 | n/a | 8.56 | 9.86 |
| llama-8b b16 s2048 prefill fp16 | TP1xPP2 m=8 | 2 | 1831.9 | n/a | 17.8873 | 0.05 | 0.08 / 0.11 | 8.03 | 8.90 |
| llama-8b b16 s2048 prefill fp16 | TP2xPP1 | 2 | 1895.3 | n/a | 17.2890 | 0.29 | n/a | 8.56 | 8.95 |
| llama-8b b64 s512 prefill fp16 | TP1xPP2 m=8 | 2 | 1904.4 | n/a | 17.2063 | 0.05 | 0.08 / 0.11 | 8.03 | 8.89 |
| llama-8b b64 s512 prefill fp16 | TP2xPP1 | 2 | 2020.4 | n/a | 16.2189 | 0.29 | n/a | 8.56 | 8.96 |


![bubble.png](plots/bubble.png)
![comm_mem_llama-8b_16_128_0_fp16_premise.png](plots/comm_mem_llama-8b_16_128_0_fp16_premise.png)
![comm_mem_llama-8b_16_2048_0_fp16_premise.png](plots/comm_mem_llama-8b_16_2048_0_fp16_premise.png)
![comm_mem_llama-8b_16_512_0_fp16_premise.png](plots/comm_mem_llama-8b_16_512_0_fp16_premise.png)
![comm_mem_llama-8b_16_512_32_fp16_premise.png](plots/comm_mem_llama-8b_16_512_32_fp16_premise.png)
![comm_mem_llama-8b_1_512_0_fp16_premise.png](plots/comm_mem_llama-8b_1_512_0_fp16_premise.png)
![comm_mem_llama-8b_4_512_0_fp16_premise.png](plots/comm_mem_llama-8b_4_512_0_fp16_premise.png)
![comm_mem_llama-8b_64_512_0_fp16_premise.png](plots/comm_mem_llama-8b_64_512_0_fp16_premise.png)
![scaling_llama-8b_16_128_0_fp16_premise.png](plots/scaling_llama-8b_16_128_0_fp16_premise.png)
![scaling_llama-8b_16_2048_0_fp16_premise.png](plots/scaling_llama-8b_16_2048_0_fp16_premise.png)
![scaling_llama-8b_16_512_0_fp16_premise.png](plots/scaling_llama-8b_16_512_0_fp16_premise.png)
![scaling_llama-8b_16_512_32_fp16_premise.png](plots/scaling_llama-8b_16_512_32_fp16_premise.png)
![scaling_llama-8b_1_512_0_fp16_premise.png](plots/scaling_llama-8b_1_512_0_fp16_premise.png)
![scaling_llama-8b_4_512_0_fp16_premise.png](plots/scaling_llama-8b_4_512_0_fp16_premise.png)
![scaling_llama-8b_64_512_0_fp16_premise.png](plots/scaling_llama-8b_64_512_0_fp16_premise.png)

## 4. Checks the draft could make automatically

- Single-GPU baseline present: NO (scaling efficiency cannot be computed)
- Pipeline bubble measured: yes
- Library comparisons present: no
- Interconnect microbenchmark present: no


## 5. Analysis (human-written)

TODO: which TP/PP combination wins on each interconnect and why, supported ONLY by the tables/plots above;
state honestly where DeepSpeed/vLLM win; explain the measured pipeline bubble vs the theoretical value;
note near-linear scaling is rarely achieved (PDF s11) and report the real numbers.

## 6. Limitations

See docs/architecture.md (known limitations) and docs/decisions.md.
