# Open questions for client / mentor
| # | Question | Answer | Date |
|---|---|---|---|
| 1 | What is the cloud GPU repo/environment and how do we get access? |  |  |
| 2 | Which GPUs, how many, NVLink or PCIe? |  |  |
| 3 | Which model (or size range)? Single-GPU baseline if it does not fit? |  |  |
| 4 | Must we write pipeline scheduling ourselves, or may we use torch.distributed.pipelining? |  |  |
| 5 | Generation with KV cache in scope, or forward pass only? |  |  |
| 6 | Do the p.3 serving metrics (TTFT, p50/p95/p99, load levels) apply? |  |  |
| 7 | Tolerance and dtype for "outputs match single-GPU"? |  |  |
| 8 | Any scaling target for acceptance? |  |  |
| 9 | Compute/cost budget, who approves cloud rental? |  |  |
| 10 | Evaluation criteria and demo format? |  |  |
