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
