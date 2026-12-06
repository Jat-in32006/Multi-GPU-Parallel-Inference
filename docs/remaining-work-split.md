# Remaining work, split across four people

Status: written after the 2 × Tesla T4 (Kaggle) sessions, the NVIDIA Lab (1 × L40S-24Q) session and the hosted
dashboard deploy. It assumes the constraint we actually have: **no more than 2 GPUs at a time** (Kaggle "GPU T4 x2";
the NVIDIA Lab slot is a single GPU). Nothing below needs 4 GPUs.

Where the evidence is today: `docs/report.md` (numbers and analysis), `docs/traceability.md` (R1–R27),
`results/full/` + `results/autopilot/` + `results/libs/` (92 benchmark records + 1 comm microbenchmark),
`results/nvidia_lab/`, dashboard at https://mgpu-results-dashboard.vercel.app (read-only, real data).

## 1. What is actually left

### A. Blocked by hardware — nobody on the team can close these
| Item | Why it is blocked | What would unblock it | Owner of the ask |
|---|---|---|---|
| TP = 4 scaling numbers (R7) and TP2 × PP2 (R5) | free tier gives 2 GPUs; 6 tests skip with "needs 4 GPUs" | one 4-GPU slot anywhere (any 4 × ≥16 GiB) | C |
| NVLink vs PCIe measurement (R8) | T4 has no NVLink; no free tier does | a machine with an NVLink pair (e.g. 2 × A100/H100 SXM) | C |
| Nsight Systems profile (R6) | `nsys` needs profiling permission a Kaggle container does not grant | GPU host we control | C |

The code paths exist and are tested on CPU (`bench/sweep.py` grid, `bench/comm_microbench.py --gpu-sets`,
`launchers/profile_nsys.sh`). This is an access problem, not a coding problem — do not fake these numbers and do not
"estimate" them into the report. Item C3 is the formal ask.

### B. Runnable now on the 2 × T4 we already have (existing code, no new features)
1. **Repeat-run variance** — every table is currently n = 1; the report's own limitation says differences below ~5 %
   must not be read as real.
2. **Decode-length sweep** — only 32 new tokens was measured; KV-cache behaviour at 128 tokens is unmeasured.
3. **Real-model scaling** — §5 uses random-weight Llama shapes; only §7 uses real TinyLlama weights. Scaling on a
   real checkpoint with TP/PP is missing.
4. **Week-9 optimisation** — `--pp-scatter` exists but was never benchmarked against the baseline; no comm/compute
   overlap or bucketing experiment was run.
5. **Demo recording** — Week 10 asks for a demo; `scripts/demo.py` runs on CPU, but no recorded GPU demo exists.

### C. Needs no GPU at all
6. **Report finalisation** — abstract, related work, conclusions, "which config for which interconnect" table, figures,
   PDF export.
7. **Client/mentor answers** — all 10 questions in `docs/open-questions.md` are still unanswered (tolerance D7, model
   D2, p.3 serving metrics, evaluation format), plus the hardware ask.
8. **CI + test coverage** — no CI runs the CPU suite; the Vercel API function and the bundle script have no tests.
9. **Doc consistency** — README/status drift, `docs/week-by-week.md` Week 10 row, `docs/dashboard.md`.
10. **Planner calibration** — the 25 % memory headroom in `bench/plan.py` is a guess; measured peak memory can settle it.

## 2. Assignment

Each person has one primary deliverable and one secondary. Effort is a working estimate, not a promise.

### Person A — Experiment reliability (GPU, ~8 h of Kaggle quota)
**A1 (primary) Variance study.** Re-run 6 configurations × 3 repeats on llama-3b: single-GPU b16 s512, TP2×PP1
b16 s512, TP1×PP2 m=1/4/8 b16 s512, TP2×PP1 b16 s512 32 new tokens.
- Script: loop `bench/run_bench.py` (or `bench/run_all.py --batch 16 --seq 512`) with distinct `--out results/variance/r1..r3`.
- Output: `results/variance/raw.jsonl`, a mean ± std / CV table in `results/variance/plots/`.
- Report change: add error bars to §5.1 and replace the "single run per configuration" limitation with the measured CV.

**A2 (secondary) Decode sweep.** New tokens 32 and 128 at batch 1/8/32 for single-GPU, TP2×PP1, TP1×PP2 m=2 →
`results/decode/`. Report change: one table of TPOT/latency by generation length (§5.1).

**A3 (secondary, after A1/A2) Demo.** Kaggle session with `launchers/serve.sh` + the dashboard loaded with the real
`results/`, screen-record 2–3 minutes (hardware check → results tab → scaling chart), write `docs/demo.md` with the link
and the exact commands.

Acceptance: every new record comes from `bench/` (no hand-written JSONL), seeds and env recorded by `common/envinfo.py`,
and the numbers in the report are regenerated from the files, not typed from memory.

### Person B — Real model and optimisation (GPU, ~10 h)
**B1 (primary) Real-model scaling.** TinyLlama-1.1B real HF weights, TP2×PP1 and TP1×PP2 with m ∈ {1,2,4},
batch {1,8,16}, seq {128,512}, 32 new tokens → `results/realmodel/`.
- Use the same loader the library comparison used (`models/hf_loader.py`), fp16, same prompts/seeds.
- Report change: §5.4 "real weights vs random weights", stating where the two disagree and why (weight layout, real
  attention shapes).

**B2 (secondary) Optimisation experiment.** Same model and workload, four arms: baseline, `--pp-scatter`,
tuned micro-batch count, and (only if it can be justified) bucketed all-reduce or comm/compute overlap in
`pp/pipeline.py` / `tp/layers.py`.
- Output: `results/optim/raw.jsonl`, a delta table (tok/s, comm fraction, peak memory per GPU).
- Report change: §6.2 "what the optimisation bought, and what it did not". Negative results are reported as such.

Acceptance: identical model/workload/seeds across arms; ≥ 3 repeats on the best 3 configurations (reuse A1's harness);
no claim of a speedup without a measured baseline in the same session.

### Person C — Interconnect, planner, hardware ask (no GPU, ~6 h)
**C1 (primary) Interconnect analysis depth.** From the existing `results/full/comm.jsonl`:
- record the link generation/width (`nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current`) and put
  achieved vs theoretical bandwidth next to the measured 4.0 GB/s all-reduce / 9.6–10.0 GB/s P2P;
- add the message-size roofline (latency floor 62 µs vs bandwidth asymptote) and say where each regime binds;
- add a short **clearly labelled projection** for NVLink (measured PCIe curve + published NVLink bandwidth), marked
  "projection, not measurement" in both the report and the dashboard copy. No NVLink number may appear without that label.

**C2 (secondary) Planner calibration.** Using measured peak memory per GPU across `results/*/raw.jsonl`, compute the real
activation/context overhead per shape; update the 25 % headroom default in `bench/plan.py`, pin the measured points in
`tests/test_plan.py`, and note the calibration in decision D11.

**C3 (secondary) Hardware-gap dossier + escalation.** One page: which 6 tests skip, what TP2×PP2 and NVLink-vs-PCIe would
add, the exact commands (`pytest tests/test_gpu_nccl.py -q`, `python bench/run_all.py --gpus 4 ...`,
`launchers/profile_nsys.sh 2 1`), and estimated GPU-hours (≈ 3 h for TP=4 grid, ≈ 1 h for the link pairs). Hand it to D
for the client email.

Acceptance: every number in C1/C2 traceable to a record; the projection is labelled everywhere it appears; no change to
`bench/plan.py` behaviour without a test.

### Person D — Report, client loop, CI (no GPU, ~7 h)
**D1 (primary) Report finalisation.** Abstract/executive summary, related work (Megatron-LM TP, GPipe/1F1B PP,
vLLM/PagedAttention, DeepSpeed-Inference), conclusions, a recommendation table ("PCIe pair → PP with many
micro-batches; NVLink pair → TP; model > 1 GPU → whichever TP/PP split fits"), limitations rewritten from what A/B
actually closed, embedded figures, and a PDF export (`bench/make_report.py` + pandoc or the dashboard's Report tab).
Merge A/B's sections as they land; do not rewrite their numbers.

**D2 (secondary) Client/mentor loop.** Send `docs/open-questions.md` (10 questions) plus C3's hardware ask, fill in the
answers, update `docs/decisions.md` (D1, D2, D5, D7, D8, D9, D10).

**D3 (secondary) CI + coverage.** GitHub Actions: `pip install -r requirements.txt && pytest tests -q` (CPU, gloo) and
`cd frontend && npm ci && npm test && npm run build`. Add tests for `frontend/api/[...path].js` (route parsing, read-only
501 for writes, snapshot shape) and for `scripts/bundle_results.py` (dedupe + counts). Keep
`tests/test_traceability.py` honest when statuses change.

**D4 (secondary) Doc consistency.** README status block, `docs/week-by-week.md` Week 10 row, `docs/dashboard.md`,
`docs/runbook.md` — after A/B/C land.

Acceptance: CI green on `main`; report has no number that is not in `results/`; open-questions table filled or explicitly
marked "asked, awaiting reply".

## 3. Order and dependencies

| Day | A | B | C | D |
|---|---|---|---|---|
| 1 | A1 setup, first repeat | B1 real-model run 1 | C1 measurement + roofline | D3 CI, D4 doc fixes |
| 2 | A1 repeats 2–3 | B1 run 2, B2 arm design | C2 headroom fit | D2 send questions |
| 3 | A2 decode sweep | B2 arms 1–2 | C3 dossier | D1 abstract + related work |
| 4 | merge A1/A2 numbers | B2 arms 3–4 + repeats | C1 projection text | D1 merge A1/A2 sections |
| 5 | A3 demo recording | B2 analysis, report §6.2 | C2 tests | D1 merge B sections, PDF |

Coordination rules
- Kaggle allows **2 concurrent GPU sessions and 30 GPU-hours per week**: A and B are the only two GPU users; do not start
  a third session, and stop sessions when a run ends (an idle session burns the weekly quota).
- A session is capped at **9 h**: keep each run under ~2 h and write to a distinct `--out` directory so a timeout loses
  one repeat, not the study.
- Every GPU result is merged as JSONL plus the session log; the dashboard is refreshed afterwards with
  `python scripts/bundle_results.py` then `cd frontend && vercel deploy --prod --yes --project mgpu-results-dashboard`.
- One PR per item, titled with the item id (`A1 variance study`), so review does not block on the whole batch.

## 4. What "finished" means for this hand-over

- A and B: new records exist in `results/`, the report tables cite them, and the limitations section no longer mentions
  n = 1 or "real weights untested".
- C: interconnect section has achieved-vs-theoretical numbers, the planner's headroom is calibrated by data, and the
  hardware ask is written and sent.
- D: report PDF exists, CI is green, all 10 client questions are answered or marked awaiting reply, docs agree with code.
- Still open and correctly labelled as hardware-gated: TP = 4, TP2 × PP2, NVLink-vs-PCIe measurement, Nsight profiling.
  These stay in the limitations and in `docs/traceability.md` with `needs-gpu` — that is the honest end state, not a gap
  in the work.
