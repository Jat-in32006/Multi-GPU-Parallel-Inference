# Technical report (DRAFT generated from measured data)

## 1. Setup

- GPUs: [] (count 0), driver: 566.07
- CUDA (torch build): None, NCCL: None, packages: {'torch': '2.4.1+cpu', 'deepspeed': None, 'vllm': None, 'transformers': '4.55.4', 'numpy': '1.26.4'}
- Python 3.12.10, platform Windows-11-10.0.26300-SP0
- Topology (`nvidia-smi topo -m`):

```
ERROR: Option -m is missing its value. Please run 'nvidia-smi -h' for help.
```

- Systems measured: hf-single, own-parallel; records: 16
- Models/presets: ['llama-tiny']

## 2. Correctness

TODO: paste `pytest` output (CPU/gloo and GPU/NCCL) and the tolerance agreed with the mentor (decision D7).

## 3. Results

| workload | system | GPUs | tokens/s | scaling eff. | latency mean (s) | comm frac | bubble measured / theory | max weights/GPU (GB) | peak mem/GPU (GB) |
|---|---|---|---|---|---|---|---|---|---|
| llama-tiny b2 s8 prefill fp32 | single-GPU HF | 1 | 1240.2 | 1.00 | 0.0129 | 0.00 | n/a | 0.00 | n/a |
| llama-tiny b2 s8 prefill fp32 | TP1xPP2 m=2 | 2 | 2488.9 | 1.00 | 0.0064 | 0.21 | 0.33 / 0.33 | 0.00 | n/a |
| llama-tiny b2 s8 prefill fp32 | TP2xPP1 | 2 | 721.3 | 0.29 | 0.0222 | 0.59 | n/a | 0.00 | n/a |
| llama-tiny b4 s8 prefill fp32 | TP1xPP1 | 1 | 3463.8 | 1.23 | 0.0092 | 0.00 | n/a | 0.00 | n/a |
| llama-tiny b4 s8 prefill fp32 | single-GPU HF | 1 | 2817.4 | 1.00 | 0.0114 | 0.00 | n/a | 0.00 | n/a |
| llama-tiny b4 s8 prefill fp32 | TP1xPP2 m=1 | 2 | 5395.8 | 0.96 | 0.0059 | 0.25 | 0.34 / 0.50 | 0.00 | n/a |
| llama-tiny b4 s8 prefill fp32 | TP2xPP1 | 2 | 2142.9 | 0.38 | 0.0149 | 0.60 | n/a | 0.00 | n/a |
| llama-tiny b4 s8 4 new tokens fp32 | TP1xPP1 | 1 | 467.5 | 0.87 | 0.0342 | 0.00 | n/a | 0.00 | n/a |
| llama-tiny b4 s8 4 new tokens fp32 | single-GPU HF | 1 | 539.4 | 1.00 | 0.0297 | 0.00 | n/a | 0.00 | n/a |
| llama-tiny b4 s8 4 new tokens fp32 | TP1xPP2 m=1 | 2 | 532.9 | 0.49 | 0.0300 | 0.53 | 0.32 / 0.50 | 0.00 | n/a |
| llama-tiny b4 s8 4 new tokens fp32 | TP2xPP1 | 2 | 251.3 | 0.23 | 0.0637 | 0.59 | n/a | 0.00 | n/a |
| llama-tiny b4 s16 prefill fp32 | single-GPU HF | 1 | 3529.0 | 1.00 | 0.0181 | 0.00 | n/a | 0.00 | n/a |
| llama-tiny b4 s16 prefill fp32 | TP1xPP2 m=2 | 2 | 9885.8 | 1.40 | 0.0065 | 0.17 | 0.30 / 0.33 | 0.00 | n/a |
| llama-tiny b4 s16 prefill fp32 | TP2xPP1 | 2 | 2383.2 | 0.34 | 0.0269 | 0.59 | n/a | 0.00 | n/a |


![allreduce.png](plots\allreduce.png)
![bubble.png](plots\bubble.png)
![comm_mem_llama-tiny_2_8_0_fp32_scaling.png](plots\comm_mem_llama-tiny_2_8_0_fp32_scaling.png)
![comm_mem_llama-tiny_4_16_0_fp32_scaling.png](plots\comm_mem_llama-tiny_4_16_0_fp32_scaling.png)
![comm_mem_llama-tiny_4_8_0_fp32_scaling.png](plots\comm_mem_llama-tiny_4_8_0_fp32_scaling.png)
![comm_mem_llama-tiny_4_8_4_fp32_scaling.png](plots\comm_mem_llama-tiny_4_8_4_fp32_scaling.png)
![p2p_matrix_all2.png](plots\p2p_matrix_all2.png)
![scaling_llama-tiny_2_8_0_fp32_scaling.png](plots\scaling_llama-tiny_2_8_0_fp32_scaling.png)
![scaling_llama-tiny_4_16_0_fp32_scaling.png](plots\scaling_llama-tiny_4_16_0_fp32_scaling.png)
![scaling_llama-tiny_4_8_0_fp32_scaling.png](plots\scaling_llama-tiny_4_8_0_fp32_scaling.png)
![scaling_llama-tiny_4_8_4_fp32_scaling.png](plots\scaling_llama-tiny_4_8_4_fp32_scaling.png)

## 4. Checks the draft could make automatically

- Single-GPU baseline present: yes
- Pipeline bubble measured: yes
- Library comparisons present: no
- Interconnect microbenchmark present: yes (1 runs)

- comm microbench `all2`: all-reduce bus bandwidth at largest size 0.2 GB/s, smallest-size latency 1287 us

## 5. Analysis (human-written)

TODO: which TP/PP combination wins on each interconnect and why, supported ONLY by the tables/plots above;
state honestly where DeepSpeed/vLLM win; explain the measured pipeline bubble vs the theoretical value;
note near-linear scaling is rarely achieved (PDF s11) and report the real numbers.

## 6. Limitations

See docs/architecture.md (known limitations) and docs/decisions.md.
