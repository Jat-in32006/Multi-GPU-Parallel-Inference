| workload | system | GPUs | tokens/s | scaling eff. | latency mean (s) | comm frac | bubble measured / theory | max weights/GPU (GB) | peak mem/GPU (GB) |
|---|---|---|---|---|---|---|---|---|---|
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b1 s512 prefill fp16 | single-GPU HF | 1 | 5056.2 | 1.00 | 0.1013 | 0.00 | n/a | 2.20 | 2.31 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b1 s512 prefill fp16 | TP1xPP2 m=1 | 2 | 8935.1 | 0.88 | 0.0573 | 0.25 | 0.26 / 0.50 | 1.10 | 1.15 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b1 s512 prefill fp16 | TP2xPP1 | 2 | 8310.7 | 0.82 | 0.0616 | 0.37 | n/a | 1.17 | 1.27 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b8 s128 prefill fp16 | single-GPU HF | 1 | 7168.5 | 1.00 | 0.1428 | 0.00 | n/a | 2.20 | 2.30 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b8 s128 prefill fp16 | TP1xPP2 m=4 | 2 | 11769.6 | 0.82 | 0.0870 | 0.11 | 0.12 / 0.20 | 1.10 | 1.13 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b8 s128 prefill fp16 | TP2xPP1 | 2 | 7214.2 | 0.50 | 0.1419 | 0.31 | n/a | 1.17 | 1.26 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b8 s512 prefill fp16 | TP1xPP1 | 1 | 9234.4 | 1.68 | 0.4436 | 0.00 | n/a | 2.20 | 2.48 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b8 s512 prefill fp16 | single-GPU HF | 1 | 5511.8 | 1.00 | 0.7431 | 0.00 | n/a | 2.20 | 3.03 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b8 s512 prefill fp16 | TP1xPP2 m=4 | 2 | 14523.7 | 1.32 | 0.2820 | 0.14 | 0.14 / 0.20 | 1.10 | 1.19 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b8 s512 prefill fp16 | TP2xPP1 | 2 | 10848.8 | 0.98 | 0.3776 | 0.47 | n/a | 1.17 | 1.41 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b8 s512 32 new tokens fp16 | TP1xPP1 | 1 | 186.3 | 1.40 | 1.3741 | 0.00 | n/a | 2.20 | 2.58 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b8 s512 32 new tokens fp16 | single-GPU HF | 1 | 132.6 | 1.00 | 1.9304 | 0.00 | n/a | 2.20 | 3.12 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b8 s512 32 new tokens fp16 | TP1xPP2 m=1 | 2 | 222.0 | 0.84 | 1.1531 | 0.50 | 0.25 / 0.50 | 1.10 | 1.45 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b8 s512 32 new tokens fp16 | TP2xPP1 | 2 | 162.3 | 0.61 | 1.5775 | 0.23 | n/a | 1.17 | 1.46 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b16 s512 prefill fp16 | single-GPU HF | 1 | 5350.1 | 1.00 | 1.5312 | 0.00 | n/a | 2.20 | 3.85 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b16 s512 prefill fp16 | TP1xPP2 m=4 | 2 | 13586.9 | 1.27 | 0.6029 | 0.14 | 0.15 / 0.20 | 1.10 | 1.27 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 b16 s512 prefill fp16 | TP2xPP1 | 2 | 10431.6 | 0.97 | 0.7853 | 0.46 | n/a | 1.17 | 1.33 |
