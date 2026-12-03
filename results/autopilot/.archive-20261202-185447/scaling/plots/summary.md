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
