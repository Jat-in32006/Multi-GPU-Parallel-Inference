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
