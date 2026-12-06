# Remaining work, split across the four of us

Written after the 2 × Tesla T4 (Kaggle) sessions, the NVIDIA Lab (1 × L40S-24Q) session and the hosted dashboard deploy.
It assumes the constraint we actually have: **no more than 2 GPUs at a time** (Kaggle "GPU T4 x2"; the NVIDIA Lab slot is
a single GPU). Nothing below needs 4 GPUs.

Where the evidence is today: `docs/report.md` (numbers and analysis), `docs/traceability.md` (R1–R27),
`results/full/` + `results/autopilot/` + `results/libs/` (92 benchmark records + 1 comm microbenchmark),
`results/nvidia_lab/`, dashboard at https://mgpu-results-dashboard.vercel.app (read-only, real data).

Who owns what, and why nobody can be accused of redoing someone else's work: `docs/credits.md`. Read that before
claiming anything.

## 1. What is actually left

### A. Blocked by hardware — nobody can close these, so nobody is assigned them as delivery
| Item | Why it is blocked | What would unblock it | Who asks |
|---|---|---|---|
| TP = 4 scaling numbers (R7) and TP2 × PP2 (R5) | free tier gives 2 GPUs; 6 tests skip with "needs 4 GPUs" | one 4-GPU slot anywhere (4 × ≥16 GiB) | Gauree |
| NVLink vs PCIe measurement (R8) | T4 has no NVLink; no free tier does | a machine with an NVLink pair (2 × A100/H100 SXM) | Gauree |
| Nsight Systems profile (R6) | `nsys` needs profiling permission a Kaggle container does not grant | a GPU host we control | Gauree |

The code paths exist and are tested on CPU (`bench/sweep.py` grid, `bench/comm_microbench.py --gpu-sets`,
`launchers/profile_nsys.sh`). This is an access problem, not a coding problem — no one estimates these numbers into the
report, and no one is marked down for not delivering them.

### B. Runnable now on the 2 × T4 we still have (existing code, no new features)
1. **Repeat-run variance** — every table is currently n = 1; the report's own limitation says differences below ~5 %
   must not be read as real.
2. **Decode-length sweep** — only 32 new tokens was measured; 128 tokens is unmeasured.
3. **Real-model scaling** — §5 uses random-weight Llama shapes; only §7 uses real TinyLlama weights. Scaling on a real
   checkpoint with TP/PP is missing.
4. **Week-9 optimisation** — `--pp-scatter` exists but was never benchmarked against the baseline; no
   comm/compute-overlap or bucketed all-reduce experiment was run.
5. **Demo recording** — Week 10 asks for a demo; `scripts/demo.py` runs on CPU, but no recorded GPU demo exists.

### C. Needs no GPU at all
6. **Report finalisation** — abstract, related work, conclusions, "which config for which interconnect", figures, PDF.
7. **Client/mentor answers** — all 10 questions in `docs/open-questions.md` are unanswered (tolerance D7, model D2, p.3
   metrics, evaluation format), plus the hardware ask.
8. **CI + test coverage** — no CI runs the CPU suite; the Vercel API function and the bundle script have no tests.
9. **Doc consistency** — `docs/week-by-week.md` Week 10 row, `docs/dashboard.md`, `docs/runbook.md`.
10. **Planner calibration** — the 25 % memory headroom in `bench/plan.py` is a guess; measured peak memory settles it.

## 2. Assignment

One owner per artifact. If two names were in the room when a run happened, the run still has one operator and that
operator's name goes in the results `README.md` — that is the record, not memory of who was sitting there.

### Pranav Samal — reproducibility and demo (GPU, ~10 h of Kaggle quota)
He has already taken the programme end to end, so he owns the harness: the run must be repeatable by someone else, and
he is the one who proves it.

**P1 (primary) Variance study.** 6 configurations × 3 repeats on llama-3b: single-GPU b16 s512, TP2×PP1 b16 s512,
TP1×PP2 m=1/4/8 b16 s512, TP2×PP1 b16 s512 32 new tokens.
- Output: `results/variance/r1..r3/raw.jsonl` + `results/variance/README.md` (owner, Kaggle account, session start/end,
  commit hash) + a mean ± std / CV table in `results/variance/plots/`.
- Report change: error bars in §5.1, and the "single run per configuration" limitation replaced by the measured CV.

**P2 (secondary) Decode sweep.** New tokens 32 and 128 at batch 1/8/32 for single-GPU, TP2×PP1, TP1×PP2 m=2 →
`results/decode/`. Report change: one table of TPOT/latency by generation length (§5.1).

**P3 (secondary, after P1) Demo.** Kaggle session with `launchers/serve.sh` and the dashboard on the real `results/`,
screen-record 2–3 minutes (readiness → results → scaling chart), write `docs/demo.md` with the link and exact commands.

Files he owns: `results/variance/**`, `results/decode/**`, `docs/demo.md`. He does not edit `docs/report.md` (Anushka
merges, verbatim, with his name on the section) and does not touch `results/realmodel/**` or `results/optim/**`.

Acceptance: every new record produced by `bench/`, seeds and environment recorded by `common/envinfo.py`, and the numbers
in the report regenerated from the files rather than typed from memory.

### Ashwin V S — new measurements (GPU, ~12 h)
His own Kaggle account and his own sessions, so the records are his: nothing is inherited from the earlier shared run.

**A1 (primary) Real-model scaling.** TinyLlama-1.1B real HF weights (`models/hf_loader.py`), TP2×PP1 and TP1×PP2 with
m ∈ {1,2,4}, batch {1,8,16}, seq {128,512}, 32 new tokens → `results/realmodel/raw.jsonl` + `README.md` with provenance.
- Report change: §5.4 "real weights vs random weights", saying where the two disagree and why (weight layout, real
  attention shapes).

**A2 (secondary) Optimisation experiment.** Same model and workload, four arms: baseline, `--pp-scatter`, tuned
micro-batch count, and (only if justifiable) bucketed all-reduce or comm/compute overlap in `pp/pipeline.py` /
`tp/layers.py`.
- Output: `results/optim/raw.jsonl`, delta table (tok/s, comm fraction, peak memory per GPU).
- Report change: §6.2 "what the optimisation bought, and what it did not". Negative results are reported as such.

Files he owns: `results/realmodel/**`, `results/optim/**`, plus any code change made for A2. He does not edit
`docs/report.md`, does not re-run `results/full/**` (that baseline is closed), and does not edit Pranav's variance
harness.

Acceptance: identical model/workload/seeds across arms; ≥ 3 repeats on the best 3 configurations; no speedup claimed
without a baseline measured in the same session.

### Gauree Hatkar — interconnect, planner, hardware ask (no GPU, ~7 h)
She was in the measurement session, so she owns reading the numbers we already have — no new GPU time needed, which is
why her lane cannot collide with the other two.

**G1 (primary) Interconnect analysis.** From `results/full/comm.jsonl` and `results/nvidia_lab/`:
- record link generation/width (`nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current`) and put achieved
  vs theoretical bandwidth beside the measured 4.0 GB/s all-reduce / 9.6–10.0 GB/s P2P;
- add the message-size roofline (62 µs latency floor vs the bandwidth asymptote) and say where each regime binds;
- add a short **clearly labelled projection** for NVLink (measured PCIe curve + published NVLink bandwidth), marked
  "projection, not measurement" in the report and the dashboard copy. No NVLink number without that label.
- Output: `docs/interconnect-analysis.md` (her file) and a proposed §6 replacement text for Anushka to merge.

**G2 (secondary) Planner calibration.** From measured peak memory across `results/*/raw.jsonl`, compute the real
activation/context overhead per shape; update the 25 % headroom default in `bench/plan.py`, pin measured points in
`tests/test_plan.py`, note the calibration in decision D11.

**G3 (secondary) Hardware-gap dossier.** One page: which 6 tests skip, what TP2×PP2 and NVLink-vs-PCIe would add, exact
commands (`pytest tests/test_gpu_nccl.py -q`, `python bench/run_all.py --gpus 4 ...`, `launchers/profile_nsys.sh 2 1`),
estimated GPU-hours (≈ 3 h for the TP=4 grid, ≈ 1 h for the link pairs). Hand it to Anushka for the client email.

Files she owns: `docs/interconnect-analysis.md`, `bench/plan.py`, `tests/test_plan.py`. She proposes report text but does
not commit to `docs/report.md`; she does not touch GPU result directories.

Acceptance: every number traceable to a record; the projection labelled everywhere it appears; no change to
`bench/plan.py` behaviour without a test.

### Anushka More — delivery: report, CI, client loop (no GPU, ~9 h)
Starting from zero outside the earlier runs, so her lane is deliberately independent of GPU time: she can begin on day
one and nothing waits on her being "in the room".

**M1 (primary, start immediately) CI + coverage.** GitHub Actions: `pip install -r requirements.txt && pytest tests -q`
(CPU, gloo) and `cd frontend && npm ci && npm test && npm run build`. Add tests for `frontend/api/[...path].js` (route
parsing, read-only 501 for writes, snapshot shape) and for `scripts/bundle_results.py` (dedupe + counts). Keep
`tests/test_traceability.py` honest when statuses change.

**M2 (primary) Report finalisation.** Abstract/executive summary, related work (Megatron-LM TP, GPipe/1F1B PP,
vLLM/PagedAttention, DeepSpeed-Inference), conclusions, a recommendation table ("PCIe pair → PP with many micro-batches;
NVLink pair → TP; model > 1 GPU → whichever TP/PP split fits"), limitations rewritten from what was actually closed,
embedded figures, PDF export (`bench/make_report.py` + pandoc or the dashboard's Report tab).
Merge the sections the other three hand over **verbatim**, with their names on them — she edits style and flow, she does
not rewrite their numbers.

**M3 (secondary) Client/mentor loop.** Send `docs/open-questions.md` (10 questions) plus Gauree's hardware ask; fill in
the answers; update `docs/decisions.md` (D1, D2, D5, D7, D8, D9, D10).

**M4 (secondary) Doc consistency.** `docs/week-by-week.md` Week 10 row, `docs/dashboard.md`, `docs/runbook.md`, README —
after the others land.

Files she owns: `docs/report.md`, `.github/workflows/**`, `docs/open-questions.md`, `docs/decisions.md`,
`frontend/api/test/**`. She does not edit `results/**` at all, and does not edit `docs/interconnect-analysis.md`.

Acceptance: CI green on `main`; no number in the report that is not in `results/`; open-questions table filled or marked
"asked, awaiting reply".

## 3. Order and dependencies

| Day | Pranav | Ashwin | Gauree | Anushka |
|---|---|---|---|---|
| 1 | P1 setup, first repeat | A1 run 1 | G1 measurement + roofline | M1 CI, M4 doc fixes |
| 2 | P1 repeats 2–3 | A1 run 2, A2 arm design | G2 headroom fit | M3 send questions |
| 3 | P2 decode sweep | A2 arms 1–2 | G3 dossier | M2 abstract + related work |
| 4 | merge P1/P2 numbers | A2 arms 3–4 + repeats | G1 projection text | M2 merge P1/P2 sections |
| 5 | P3 demo recording | A2 analysis, §6.2 text | G2 tests | M2 merge A/G sections, PDF |

Coordination rules
- Kaggle gives **30 GPU-hours per week per account** and **9 h per session**: Pranav and Ashwin use their own accounts,
  so their quota is separate; keep each run under ~2 h and write to a distinct `--out` so a timeout costs one repeat.
- Every GPU result is merged as JSONL plus the session log and a `README.md` naming the operator; afterwards refresh the
  dashboard with `python scripts/bundle_results.py` then
  `cd frontend && vercel deploy --prod --yes --project mgpu-results-dashboard`.
- One PR per item, titled with the item id and the owner (`P1 variance study — Pranav`), so credit is one `git log` away.
- Cross-review: Pranav reviews Ashwin's PRs, Ashwin reviews Pranav's, Gauree reviews Anushka's report PR, Anushka reviews
  Gauree's analysis PR. A reviewer's name goes in the PR, never in the artifact — reviewers are not authors.
- If something slips, reassign it **openly in this file** with the date. Silent takeover of another person's task is
  exactly what starts disputes, so it is not allowed.

## 4. What "finished" means for this hand-over

- Pranav: variance and decode records exist with provenance, CV replaces the n = 1 caveat, demo recorded.
- Ashwin: real-weight and optimisation records exist, §5.4/§6.2 cite them.
- Gauree: achieved-vs-theoretical interconnect numbers, calibrated planner, hardware ask written and sent.
- Anushka: report PDF exists, CI green, all 10 client questions answered or marked awaiting reply, docs agree with code.
- Still open and correctly labelled hardware-gated: TP = 4, TP2 × PP2, NVLink-vs-PCIe measurement, Nsight profiling.
  They stay in the limitations and in `docs/traceability.md` with `needs-gpu` — the honest end state, not a gap in the work.
