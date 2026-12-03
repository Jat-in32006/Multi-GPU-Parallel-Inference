# Decision register: open questions and the assumptions the code currently makes
Rule: assumptions below are PROVISIONAL placeholders so work could proceed; each must be confirmed or replaced.

| ID | Decision | Current assumption in code | Impact if wrong | Confirm with |
|---|---|---|---|---|
| D1 | GPU model/count/interconnect | Any N>=2 CUDA GPUs; sweeps skip configs with tp*pp > N; interconnect study via `--gpu-sets` + microbenchmark | Sweep set, NVLink-vs-PCIe study | Client |
| D2 | Model | Two paths: from-scratch GPT presets (random weights) AND Llama/Qwen2-family with real HF weights (or random weights at llama-1b/3b/8b shapes). Model/licence not chosen | If the client's model is another architecture, a new block is needed | Client/mentor |
| D3 | Build vs reuse | TP layers AND pipeline scheduling written ourselves (`torch.distributed.pipelining` not used) | Weeks 5-6 scope | Mentor |
| D4 | Supported TP/PP configs | tp must divide heads, kv-heads, ffn; pp <= layers; vocab padded automatically | Config grid | Derived from D1/D2 |
| D5 | Workload | Prefill (one forward) and greedy generation with KV cache; random token ids; fixed-batch TTFT/TPOT; no load-sweep serving metrics | Metric set | Mentor |
| D6 | Versions | Unpinned; recorded per result by `common/envinfo.py` | Reproducibility | Us, once machine known |
| D7 | Tolerance/dtype for "match" | CPU tests: fp32, atol 1e-4..2e-4 and EXACT greedy tokens. GPU tests use placeholder tolerances (fp32 1e-3, fp16 2e-2, bf16 5e-2) | Pass/fail criterion | Mentor |
| D8 | Deliverable format/criteria | Code + plots + generated draft report + demo script (`scripts/demo.py`) | Report shape | Client |
| D9 | Budget | `bench/run_all.py` is one command for the full programme; no cost estimate made | Cloud spend | Client |
| D10 | Extras not in the PDF | `--pp-scatter`, `comm_microbench`, Qwen2 support, TTFT/TPOT, `make_report`, the results dashboard (readiness, programme runner, per-stage timeline, report editor) were added to support Weeks 7-10; each is optional | Scope creep | Mentor |
| D12 | Hardware actually used for the measurements | Kaggle "GPU T4 x2" free tier: 2 × Tesla T4, 14.56 GiB usable each, PCIe host-bridge link, fp16 only, 9 h session limit, max 2 concurrent GPU sessions | NVLink-vs-PCIe (R8), TP=4 / TP2×PP2 (R7), DeepSpeed/vLLM (R4/R15/R23) stay unmeasured until a 4-GPU or NVLink machine is available | Us; see `docs/environment.md` |
| D11 | Automatic choices made by the autopilot | Model = random-weight shapes of public 1B-70B Llama sizes; 25% memory headroom; bf16 only if native; tiers = largest model that fits one GPU (baseline) and smallest that does not (premise); GPU correctness tests gate the benchmarks | If the client wants a specific model or different headroom/dtype, pass `--model-path`/`--headroom` or change `bench/autopilot.py` | Mentor |
