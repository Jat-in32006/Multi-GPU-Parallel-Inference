# Open questions for client / mentor

Questions sent on: *(fill in date when sent)*
Sent by: Pranav Samal

---

| # | Question | Answer | Date answered |
|---|---|---|---|
| 1 | What is the cloud GPU environment and how do we get access? | Closed: Kaggle free tier only (30 GPU-h/week per account, 2 × Tesla T4). NVIDIA Lab slot was a one-time grant and is gone. | — |
| 2 | Which GPUs, how many, NVLink or PCIe? | We measured 2 × Tesla T4, PCIe/PHB, no NVLink. If the client can supply a 4-GPU or NVLink-equipped machine, TP=4 and NVLink-vs-PCIe (R7, R8) could be run. | asked, awaiting reply |
| 3 | Which model (or size range)? Single-GPU baseline if it does not fit? | We used Llama-shaped presets with random weights for §3–§6 (llama-1b, llama-3b, llama-8b) and TinyLlama-1.1B (real HF weights) for §7 and Gauree's real-model run. Is that acceptable, or is a specific licensed model required? | asked, awaiting reply |
| 4 | Must pipeline scheduling be written by us, or may we use torch.distributed.pipelining? | We wrote it ourselves (`pp/pipeline.py`); `torch.distributed.pipelining` is not used. | asked, awaiting reply |
| 5 | Generation with KV cache in scope, or forward pass (prefill) only? | We measured both prefill and 32/128-token greedy decode (TTFT and TPOT recorded). | asked, awaiting reply |
| 6 | Do the p.3 serving metrics (TTFT, p50/p95/p99, load levels) apply? | TTFT and TPOT are recorded per run. No p95 load sweep was done — is a sweep required? | asked, awaiting reply |
| 7 | Tolerance and dtype for "outputs match single-GPU"? | We used fp32 atol 1e-3 and fp16 atol 2e-2 (decision D7, provisional). Greedy tokens must match exactly. Is a tighter tolerance required? | asked, awaiting reply |
| 8 | Any specific scaling target for acceptance (e.g. ≥ 1.8× on 2 GPUs)? | | asked, awaiting reply |
| 9 | Compute/cost budget, who approves cloud rental? | Currently using free-tier Kaggle only (zero cost). No approval needed unless a paid instance is required. | asked, awaiting reply |
| 10 | Evaluation criteria and demo format? | | asked, awaiting reply |

---

## Hardware gap note (for client email)

We cannot run the following without additional hardware, and these stay as labelled limitations, not planned work:

| Item | Why blocked | What would unblock it | Estimated GPU-hours |
|---|---|---|---|
| TP = 4 and TP2×PP2 (R7) | Free tier gives 2 GPUs; 6 tests skip "needs 4 GPUs" | One 4-GPU slot (4 × ≥ 16 GiB) | ~3 h |
| NVLink vs PCIe measurement (R8) | T4 has no NVLink; no free tier does | A machine with an NVLink pair (2 × A100/H100 SXM) | ~1 h |
| Nsight Systems profile (R6) | `nsys` needs profiling permission a Kaggle container does not grant | A GPU host we control | ~1 h |

The code paths exist and are tested on CPU. This is an access problem, not a coding problem.
