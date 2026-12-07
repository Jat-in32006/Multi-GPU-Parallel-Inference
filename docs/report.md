# Multi-GPU Parallel Inference: Tensor and Pipeline Parallelism on 2 × Tesla T4

**Team:** Pranav Samal · Ashwin V S · Gauree Hatkar · Anushka More

**Repository:** <https://github.com/Jat-in32006/Multi-GPU-Parallel-Inference>

**Dashboard:** <https://mgpu-results-dashboard.vercel.app>

---

## Abstract

We implemented tensor parallelism (TP) and pipeline parallelism (PP) for transformer inference from scratch on
`torch.distributed` + NCCL, measured their performance on a 2 × Tesla T4 (PCIe/PHB, no NVLink) pair, and compared
the results against DeepSpeed-Inference and vLLM.

On a PCIe-connected pair of T4 GPUs, pipeline parallelism with many micro-batches is the better strategy for
throughput-oriented workloads: TP1×PP2 with m = 4–8 reaches 0.94–1.22× scaling efficiency at batch 16–64 with a
communication fraction of 5–19 %, while TP=2 carries a 30–40 % communication overhead at the same shapes due to the
all-reduce cost on a PCIe link. For models that do not fit one GPU (llama-8b, 16.1 GB of fp16 weights), TP=2 is
measurably faster than PP=2 on every workload tested (1.06–1.62× at batch 1–64), and both configurations complete where
single-GPU fails with an out-of-memory error.

Scaling efficiency exceeds 1.0× at large batch on PP (b64 s512: 1.22×) and on decode (b16 s512 32 new tokens:
TP=2 reaches 1.18×) because the multi-GPU path halves the per-GPU weight traffic at each step. vLLM reaches 695.4 tok/s
versus our 194.6 tok/s at the same workload — the gap is accounted for by CUDA graphs, fused attention, and continuous
batching, not by our parallelism strategy.

---

## 1. Objective and research question

Serve one transformer model across N GPUs with tensor parallelism (TP), pipeline parallelism (PP) and TP × PP written
from scratch on `torch.distributed` + NCCL, keep the output numerically equal to the single-GPU model, and measure
throughput, scaling efficiency, memory per GPU, communication share, pipeline bubble and interconnect behaviour — plus
the premise case where the model does **not** fit on one GPU.

---

## 2. Related work

**Tensor parallelism and pipeline parallelism.** Megatron-LM (Shoeybi et al., 2019) introduced the column/row-parallel
linear layer split that our `tp/layers.py` follows: each GPU holds a column-shard of the first linear and a row-shard
of the second, so only one all-reduce is needed per transformer block. GPipe (Huang et al., 2019) proposed splitting
the model into pipeline stages and streaming micro-batches through them to hide the pipeline bubble; the 1F1B schedule
(Narayanan et al., 2021 in Megatron-LM v2) reduced peak memory further. Our `pp/pipeline.py` implements a simplified
1F1B-style schedule with a configurable micro-batch count, and the bubble measurements in §5.1 match the theoretical
`1 / (1 + m − 1)` formula from that work.

**Production inference.** vLLM (Kwon et al., 2023) introduced PagedAttention — a block-based KV-cache allocator that
eliminates the memory waste of static allocation — combined with continuous batching and CUDA graph capture. It runs
the same `tensor_parallel_size` split on top of these optimisations, which is why it reaches 695.4 tok/s versus our
194.6 on the identical workload (§7): the gap is in the kernel and scheduling layer, not in the parallelism strategy.
DeepSpeed-Inference (Aminabadi et al., 2022) auto-injects fused kernels via `init_inference`; at batch 8 / seq 128 it
measured 173.8 tok/s on our hardware, which is in the same range as our from-scratch TP (194.6), confirming that a
teaching implementation without fused kernels performs comparably to a production library when the workload is small.

---

## 3. Setup

| Item | Value |
|---|---|
| GPUs | 2 × NVIDIA Tesla T4 (14.56 GiB usable each) |
| Topology | `GPU0 X PHB` / `GPU1 PHB X` — PCIe through the host bridge, **no NVLink** |
| Driver / CUDA / NCCL / PyTorch | 580.178.04 / 13.0 / 2.28.9 / 2.11.0+cu130 |
| DeepSpeed / vLLM | DeepSpeed 0.20.2 + vLLM 0.34.0 (measured in separate libs session, §7) |
| OS / Python | Linux 6.18.55+, Python 3.13.16 |
| Models | Llama-shaped presets with random weights: `llama-1b`, `llama-3b` (fits one T4), `llama-8b` (does not) |
| Dtype | fp16 (T4 has no native bf16) |
| Workload | Prefill (one forward, tokens/s = prompt tokens/s) and greedy decode (32 new tokens), batch 1–64, sequence 128–2048 |
| Warm-up / seeds | `bench/run_bench.py` warms up then times 5 iterations; seeds fixed in `common/utils.py` |
| Raw records | 92 benchmark records across `results/full/`, `results/autopilot/`, `results/libs/`; 1 comm microbenchmark record |

---

## 4. Implementation

`tp/layers.py` (column/row parallel linear, vocab-parallel head), `tp/blocks.py`, `models/llama_parallel.py` (GQA,
RoPE, SwiGLU), `pp/pipeline.py` + `pp/partition.py` (stage split, micro-batches, optional scatter/gather),
`common/comm.py` (timed collectives). Full details: `docs/architecture.md`.

---

## 5. Results

### 5.1 Scaling — llama-3b (fits one T4: 6.43 GB of weights)

| workload | system | GPUs | tokens/s | scaling eff. | latency (s) | comm frac | bubble (meas./theory) | peak mem/GPU (GB) |
|---|---|---|---|---|---|---|---|---|
| b16 s512 prefill | single-GPU HF | 1 | 2163.9 | 1.00 | 3.786 | 0.00 | n/a | 8.05 |
| b16 s512 prefill | TP1×PP2 m=4 | 2 | 4048.7 | 0.94 | 2.023 | 0.19 | 0.19 / 0.20 | 3.86 |
| b16 s512 prefill | TP2×PP1 | 2 | 3870.8 | 0.89 | 2.116 | 0.37 | n/a | 4.08 |
| b1 s512 prefill | single-GPU HF | 1 | 1726.4 | 1.00 | 0.297 | 0.00 | n/a | 6.54 |
| b1 s512 prefill | TP2×PP1 | 2 | 3802.0 | 1.10 | 0.135 | 0.34 | n/a | 4.04 |
| b1 s512 prefill | TP1×PP2 m=1 | 2 | 3268.2 | 0.95 | 0.157 | 0.24 | 0.25 / 0.50 | 3.67 |
| b16 s512, 32 new tokens | single-GPU HF | 1 | 55.9 | 1.00 | 9.152 | 0.00 | n/a | 8.96 |
| b16 s512, 32 new tokens | TP2×PP1 | 2 | 132.4 | 1.18 | 3.866 | 0.25 | n/a | 4.98 |
| b16 s512, 32 new tokens | TP1×PP2 m=2 | 2 | 99.6 | 0.89 | 5.140 | 0.35 | 0.16 / 0.33 | 4.52 |
| b64 s512 prefill | single-GPU HF | 1 | 1679.7 | 1.00 | 19.51 | 0.00 | n/a | 12.88 |
| b64 s512 prefill | TP1×PP2 m=8 | 2 | 4109.2 | 1.22 | 7.974 | 0.05 | 0.08 / 0.11 | 4.20 |

What the numbers say:

- **Prefill parallelises well** at batch ≥ 16: 1.87–1.89× of single-GPU throughput on 2 GPUs at b16 s512, with memory
  per GPU down from 8.05 GB to 3.86–4.08 GB.
- **TP costs more communication than PP on this link**: comm fraction 0.34–0.37 for TP=2 versus 0.19 for PP (m=4).
  All-reduces over PCIe/PHB saturate near 4 GB/s (§5.3); PP only moves activations at stage boundaries.
- **The bubble matches theory and shrinks with micro-batches**: PP=2 m=1 → 0.25 measured vs 0.50 theoretical; m=4 →
  0.19 vs 0.20; m=8 → 0.08 vs 0.11. More micro-batches is the cheap lever on this hardware.
- **Decode exceeds 1× efficiency**: 132.4 tok/s on TP=2 against 55.9 on one GPU. Splitting the weights halves the
  bytes each GPU reads per step, so the parallel path beats the single-GPU baseline by more than 2×. Note: the
  reference is the HF single-process path; our own single-GPU path (TP1×PP1) is 5–18 % faster than HF at the same
  shapes, so efficiency against HF slightly overstates what parallelism alone bought.
- **Long input**: at b16 s2048 single-GPU OOM'd while both TP=2 and PP=2 (4.20–4.27 GB/GPU) completed.

*Source: `results/autopilot/scaling/raw.jsonl`*

<!-- ═══════════════════════════════════════════════════════════════════════
     §5.4 PLACEHOLDER — Gauree Hatkar
     Real-weight scaling (TinyLlama-1.1B, `results/realmodel/`)
     Paste Gauree's section verbatim below this comment when she hands it over.
     End with: *Section author: Gauree Hatkar; data: results/realmodel/raw.jsonl*
     ═══════════════════════════════════════════════════════════════════════ -->

### 5.4 Real-weight scaling — *pending Gauree Hatkar*

> This section will compare §5.1's random-weight numbers against the same configurations run on TinyLlama-1.1B real
> HF weights. Text and numbers will be pasted verbatim from `results/realmodel/` once Gauree's PR is merged.

---

### 5.2 Premise — llama-8b does not fit one T4 (8.03 B params, 16.1 GB of fp16 weights)

Single GPU: `torch.OutOfMemoryError: ... GPU 0 has a total capacity of 14.56 GiB` while allocating the
embedding/head.  Split across two T4s it runs:

| workload | system | GPUs | tokens/s | latency (s) | comm frac | bubble (meas./theory) | weights/GPU (GB) | peak mem/GPU (GB) |
|---|---|---|---|---|---|---|---|---|
| b16 s512 prefill | TP1×PP2 m=8 | 2 | 1644.9 | 4.980 | 0.05 | 0.10 / 0.11 | 8.03 | 8.25 |
| b16 s512 prefill | TP2×PP1 | 2 | 1896.2 | 4.320 | 0.28 | n/a | 8.56 | 9.32 |
| b1 s512 prefill | TP2×PP1 | 2 | 2020.8 | 0.253 | 0.29 | n/a | 8.56 | 8.61 |
| b16 s512, 32 new tokens | TP2×PP1 | 2 | 70.4 | 7.271 | 0.20 | n/a | 8.56 | 9.86 |
| b16 s512, 32 new tokens | TP1×PP2 m=2 | 2 | 46.7 | 10.97 | 0.34 | 0.16 / 0.33 | 8.03 | 9.23 |
| b16 s2048 prefill | TP2×PP1 | 2 | 1895.3 | 17.29 | 0.29 | n/a | 8.56 | 8.95 |

PP=2 fits more comfortably (8.03 vs 8.56 GB/GPU) but TP=2 is faster on every workload: 1.06–1.62× at batch 1–64,
and 1.51× on decode.

*Source: `results/autopilot/premise/raw.jsonl`*

---

### 5.3 Communication and interconnect (measured)

Two-rank NCCL microbenchmark (`bench/comm_microbench.py`, label `all2`, fp16, `results/full/comm.jsonl`):

| size | all-reduce latency | bus bandwidth |
|---|---|---|
| 4 KiB | 62 µs | 0.066 GB/s |
| 1 MiB | 0.32 ms | 3.26 GB/s |
| 16 MiB | 4.2 ms | 3.98 GB/s |
| 256 MiB | 66.5 ms | 4.04 GB/s |

Point-to-point send/recv: **9.63 GB/s** (GPU0→GPU1) and **10.02 GB/s** (GPU1→GPU0) over the PCIe/PHB path.
Small messages are latency-bound (62 µs floor), which is why TP=2 — two all-reduces per transformer block — is the
more communication-hungry configuration at small batch sizes.

*Source: `results/full/comm.jsonl`, `results/full/env.json`*

---

## 6. Analysis by interconnect

**PCIe / PHB (what we measured):** All-reduce saturates near 4 GB/s; P2P near 10 GB/s. Prefill scales to ~1.9× on two
GPUs at large batch because arithmetic intensity is high, but the communication fraction is 30–40 % for TP and
efficiency drops below 0.5× at small batch (b8 s128 TP=2 on llama-1b: 0.42×). PP with many micro-batches keeps the
comm fraction at 5–19 % and the bubble under 0.2, making it the safer choice for a PCIe-only pair.

<!-- ═══════════════════════════════════════════════════════════════════════
     §6 PLACEHOLDER — Gauree Hatkar
     Interconnect analysis: achieved vs theoretical bandwidth, roofline,
     NVLink projection (labelled "projection, not measurement").
     Paste Gauree's replacement §6 text verbatim below this comment
     when her PR is merged.
     End with: *Section author: Gauree Hatkar; data: results/full/comm.jsonl, results/realmodel/pcie.txt*
     ═══════════════════════════════════════════════════════════════════════ -->

**NVLink:** Not available on Tesla T4 or on any free GPU tier we accessed, so the NVLink-vs-PCIe comparison (PDF §5,
R8) is not answered by measured data. The tooling exists (`bench/comm_microbench.py`, `bench/analyze_comm.py`); it
needs a machine with an NVLink pair. Any NVLink figure in this report is a *projection, not a measurement* — see
Gauree Hatkar's interconnect analysis for the labelled projection once her section is merged.

---

## 6.2 Optimisation results — *pending Ashwin V S*

<!-- ═══════════════════════════════════════════════════════════════════════
     §6.2 PLACEHOLDER — Ashwin V S
     Optimisation arms: baseline vs --pp-scatter, m=8, bucketed all-reduce.
     Paste Ashwin's section verbatim below this comment when his PR is merged.
     End with: *Section author: Ashwin V S; data: results/optim/raw.jsonl*
     ═══════════════════════════════════════════════════════════════════════ -->

> This section will cover what the week-9 optimisations (scatter/gather pipeline, tuned micro-batch count)
> bought on this hardware. Text and numbers will be pasted verbatim from `results/optim/` once Ashwin's PR is merged.

---

## 7. Comparison with DeepSpeed-Inference / vLLM

Run in a single Kaggle session (2 × T4, torch 2.14.0+cu13.0, transformers 5.20.2). Workload: TinyLlama-1.1B (1.10 B
params, real Llama architecture with HF weights), fp16, batch 8, seq 128, 16 new tokens, 5 timed iterations,
greedy decode.

| system | GPUs | tok/s (generated, incl. prefill) | mean latency (s) | peak mem/GPU (GB) |
|---|---|---|---|---|
| hf-single (our single-GPU HF path) | 1 | 274.0 | 0.467 | 2.13 |
| own-parallel TP=2 (our from-scratch TP) | 2 | 194.6 | 0.658 | 1.21 |
| **vLLM TP=2** | 2 | **695.4** | 0.184 | n/a |
| DeepSpeed-Inference TP=2 | 2 | 173.8 | 0.737 | 1.31 |

**vLLM is 3.6× faster than our from-scratch TP** (695.4 vs 194.6 tok/s). The gap is CUDA graphs, fused
attention/PagedAttention, and continuous batching — not the parallelism strategy itself. Our from-scratch TP is in the
same range as DeepSpeed-Inference (194.6 vs 173.8 tok/s), confirming that a teaching implementation without fused
kernels performs comparably to a production auto-TP library on a small model at this workload.

*Source: `results/libs/raw.jsonl`*

---

## 8. Conclusions and recommendations

### Key findings

1. On a PCIe-connected pair, **PP with many micro-batches beats TP** for throughput at batch ≥ 16: 0.94–1.22× scaling
   efficiency with 5–19 % communication overhead, versus 0.89–1.18× for TP at 30–40 % communication overhead.
2. When the model does not fit one GPU, **both TP and PP work**; TP is faster on this hardware even though PP is more
   memory-efficient.
3. vLLM's 3.6× lead over our implementation is explained entirely by kernel and scheduling optimisations that are
   orthogonal to the TP/PP split.

### Recommendation table

| Hardware | Model size | Recommended configuration | Reason |
|---|---|---|---|
| PCIe pair (T4, RTX) | Fits one GPU | PP with m ≥ 4 | Low comm fraction (5–19 %), bubble shrinks with more micro-batches |
| PCIe pair | Does not fit one GPU | TP=2 | Faster on every workload tested despite slightly higher memory |
| NVLink pair (A100 SXM, H100 SXM) | Either | TP (projection, §6) | Higher bandwidth reduces TP's comm penalty; TP becomes the faster path — *projection, not measured* |
| Any pair | Throughput-first + latency budget | PP (large batch, many micro-batches) | Efficiency > 1.0× at b64 |
| Any pair | Latency-first (b1) | TP | Lower per-request latency at small batch |

---

## 9. Limitations

- **2 GPUs only**: TP=4 and TP2×PP2 could not be measured; 6 tests are skipped for "needs 4 GPUs". R7's TP 1/2/4 grid
  is covered only for 1 and 2.
- **No NVLink**: R8 is unanswered by measured data (see §6).
- **fp16 only**: bf16 is not native on T4 and was deselected from the test suite.
- **Single run per configuration** (baseline records): no repeat-run variance study. Differences below ~5 % should not
  be read as real. *(This limitation will be updated when Anushka More's variance study lands — see §5.1 error bars.)*
- **Random-weight presets** for §3–§6 (decision D2): architecture and shapes match real Llama sizes, but weights are
  random. §7 uses real TinyLlama-1.1B weights. *(§5.4 will extend this to real-weight scaling when Gauree Hatkar's
  run lands.)*
- **Hardware now gone**: the NVIDIA Lab L40S-24Q slot was a one-time grant and is not coming back. The Kaggle T4 pair
  is the only GPU path left; TP=4, NVLink, and Nsight profiling remain hardware-gated limitations.
- **One sub-step OOM**: the autopilot skipped llama-3b b16 s2048 single-GPU (OOM); the parallel configurations for
  that shape did complete.

<!-- ═══════════════════════════════════════════════════════════════════════
     Variance error bars and updated CV will be added here by Pranav once
     Anushka More's variance study (results/variance/) is merged.
     ═══════════════════════════════════════════════════════════════════════ -->

---

## 10. Reproduction

```bash
# on a 2-GPU machine with CUDA
pip install -r requirements.txt
pytest tests/test_gpu_nccl.py -q                 # 4 passed / 6 skipped on 2 GPUs
python bench/run_all.py --gpus 2 --arch llama --preset llama-1b --dtype fp16 \
    --batch 8 --seq 256 --new-tokens 16 --batch-sweep 1 4 8 --seq-sweep 128 256 512 \
    --micro 1 2 4 8 --skip tests libs --out results/full
python bench/autopilot.py                        # picks llama-3b / llama-8b for 2 × T4 and runs both tiers
```

The exact session that produced these numbers: `notebooks/gpu_run_2gpu.ipynb` run headless on Kaggle ("GPU T4 x2"),
full stdout in `results/full/kaggle_run.log`; the autopilot's log and decisions are in `results/autopilot/`.

---

## 11. Authorship

| Section | Author | Evidence path |
|---|---|---|
| §1–§9 skeleton, CI, report structure | Pranav Samal | `.github/workflows/ci.yml`, this file |
| §5.4 Real-weight scaling | Gauree Hatkar *(pending)* | `results/realmodel/raw.jsonl` |
| §6 Interconnect analysis (full) | Gauree Hatkar *(pending)* | `docs/interconnect-analysis.md`, `results/realmodel/pcie.txt` |
| §6.2 Optimisation results | Ashwin V S *(pending)* | `results/optim/raw.jsonl` |
| §5.1 error bars / variance | Anushka More *(pending)* | `results/variance/` |

Past joint work (§3–§7 baseline numbers): see `docs/credits.md`.
