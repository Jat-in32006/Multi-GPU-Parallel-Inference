# Architecture (implemented design, derived from PDF s2 and s3)

Status: implemented; correctness verified on CPU (gloo) against a plain reference and against Hugging Face's Llama/Qwen2.
NOT yet run on GPUs/NCCL. Choices marked *(choice)* are ours, not the PDF's.

## Flow (PDF s2)
Request batch -> split into micro-batches -> pipeline stage 1 (GPUs holding tensor-parallel shards) -> NCCL
all-reduce within each layer -> stage 2 ... -> output; metrics per stage.

## Process layout *(choice)* - `common/parallel_state.py`
`world = tp x pp`, `global_rank = pp_rank * tp + tp_rank`. TP ranks of a stage are adjacent GPUs (chatty all-reduces on the
closest links); PP is the outer dimension. One TP group per stage, one PP group per tp_rank.

## Tensor parallelism (PDF s3 bullets 1-2) - `tp/`
- `ColumnParallelLinear` / `RowParallelLinear` from scratch on `torch.distributed` (`tp/layers.py`): column = split output dim,
  no comm (optional all-gather); row = split input dim, all-reduce(sum), bias after the reduce. `load_full` (slice a full
  tensor) and `load_shard` (copy a pre-sliced shard).
- `TPBlock` (`tp/blocks.py`): q/k/v column-parallel (heads split), out-proj row-parallel, fc1 column-parallel, fc2 row-parallel
  => 2 all-reduces per layer *(Megatron-style; the PDF's "an all-reduce per layer" is the simplified statement; tests assert the count)*.
- LM head column-parallel + all-gather. Embeddings/norms replicated on every TP rank *(choice)*.

## Pipeline parallelism (PDF s3 bullet 3) - `pp/`
- Balanced layer partition or `--split` (`pp/partition.py`).
- `PipelineRunner` (`pp/pipeline.py`): GPipe-style fill/drain over micro-batches; blocking recv + async send between same-tp_rank
  neighbours; per-micro-batch KV caches per stage; generation broadcasts new tokens from the last stage every step.
- Bubble: per-rank idle fraction measured vs theoretical (p-1)/(m+p-1). Measured idle also contains p2p time and stage imbalance.
- **Week-9 optimisation (`--pp-scatter`, off by default)**: send only a 1/tp activation slice between stages and all-gather it
  inside the TP group (cuts stage-boundary bytes by tp; adds one all-gather per micro-batch). Verified equivalent on CPU; benefit unmeasured.

## Models - `models/`
- `models/reference.py`: plain single-GPU GPT, no parallel code = ground truth. GPT presets in `models/config.py` (tiny/small/large/xl).
- `models/llama_parallel.py`: **Llama/Qwen2-style** stage (RMSNorm, RoPE, grouped-query attention, SwiGLU, optional qkv bias,
  tied embeddings, vocab padded to a multiple of tp). Shape presets `llama-1b/3b/8b` (random weights) or real weights via
  `models/hf_loader.py`, which reads only each rank's slices from safetensors (single-file or sharded index).
  Verified against `LlamaForCausalLM` / `Qwen2ForCausalLM` (logits + greedy tokens). Unsupported configs (scaled RoPE, sliding window,
  MoE, other model types, tp > n_kv_heads) raise instead of running wrong.

## Measurement - `bench/`, `common/comm.py`
- All collectives/p2p go through `common/comm.py` (calls, bytes, device-synchronised time).
- `bench/run_bench.py`: timed pass, TTFT/TPOT pass, comm-timing pass, bubble pass; config + environment in every record.
  Baselines: `--impl reference` (GPT), `--impl hf` (Hugging Face on the same weights).
- `bench/sweep.py` (grid), `bench/run_all.py` (whole PDF experiment programme), `bench/analyze.py` (tables, scaling efficiency, plots),
  `bench/comm_microbench.py` + `analyze_comm.py` (all-reduce bandwidth/latency vs size, pairwise p2p matrix; supports the interconnect analysis),
  `bench/make_report.py` (draft report from data), library comparisons `bench/compare_deepspeed.py`, `bench/compare_vllm.py` (UNTESTED).

## Known limitations
- Scaled RoPE (e.g. Llama-3.1 long-context scaling), sliding window, MoE, KV-head replication when tp > n_kv_heads: not implemented.
- No 1F1B/interleaved schedule; decode runs a full fill/drain per token; no compute/communication overlap in TP layers.
- Embeddings replicated (no vocab-parallel embedding); activations between stages replicated unless `--pp-scatter`.
- p.3 serving metrics under load (p50/p95/p99 at several request rates) are NOT implemented; TTFT/TPOT are measured for a fixed batch (decision D5).
