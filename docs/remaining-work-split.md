# Remaining work, split across the four of us

Written after the 2 × Tesla T4 (Kaggle) sessions, the NVIDIA Lab (1 × L40S-24Q) session and the hosted dashboard deploy.
It assumes the constraint we actually have: **no more than 2 GPUs at a time** (Kaggle "GPU T4 x2"; the NVIDIA Lab slot is
a single GPU). Nothing below needs 4 GPUs.

Where the evidence is today: `docs/report.md` (numbers and analysis), `docs/traceability.md` (R1–R27),
`results/full/` + `results/autopilot/` + `results/libs/` (92 benchmark records + 1 comm microbenchmark),
`results/nvidia_lab/`, dashboard at https://mgpu-results-dashboard.vercel.app (read-only, real data).

Who owns what, and why nobody can be accused of redoing someone else's work: `docs/credits.md`. Read that before
claiming anything.

**Each person's copy-paste instructions (commands, outputs, acceptance): [`docs/tasks/`](tasks/README.md).**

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

## 2. GPU access (read before any run)

**Kaggle is the only GPU we can still use.** The NVIDIA Lab slot was a one-time grant and is not coming back, so no task
below depends on it; `results/nvidia_lab/` stays a closed baseline. Every GPU item runs on **Kaggle "GPU T4 x2"** from the
operator's own account: 2 × Tesla T4, fp16, PCIe/PHB, no NVLink, 30 GPU-hours per week per account, 9-hour session limit,
max 2 concurrent sessions. Anushka and Ashwin each run their own sessions, so neither borrows the other's machine or
numbers, and neither needs anyone else's quota.

The notebook that produced the existing records is `notebooks/gpu_run_2gpu.ipynb`; it shows what a working session looks
like. A new operator copies it and runs the day-one check below before starting a study.

### 2.1 Day one on Kaggle, before any experiment (30 minutes)

```bash
# Kaggle -> New notebook -> Accelerator: GPU T4 x2 -> clone your fork of this repo
python -c "import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))"   # expect 2 Tesla T4
pytest tests/test_gpu_nccl.py -q          # the correctness gate: 4 passed, 6 skipped ("needs 4 GPUs")
python bench/run_bench.py --help          # read the flags before a real run
python bench/run_bench.py --gpus 2 --tp 2 --pp 1 --arch llama --preset llama-3b --dtype fp16 \
    --batch 2 --seq 128 --new-tokens 4 --out results/smoke_<yourname>
```

The last command finishes in minutes and writes one record to `results/smoke_<yourname>/raw.jsonl`. If it does not, stop
and paste the log in the PR; do not "fix it quietly" and never edit someone else's record to make a chart. Delete the
smoke directory once it works.

## 2.2 Assignment

One owner per artifact. If two names were in the room when a run happened, the run still has one operator and that
operator's name goes in the results `README.md` — that is the record, not memory of who was sitting there.

### Anushka More — reproducibility and demo (GPU, ~12 h on her own Kaggle account)
She has not run a session yet, so hers is the running lane: she takes the commands that already produced numbers and proves
they reproduce, and she records the demo. No new code is required, and the output is measurable on its own, so her
contribution shows up in `results/` rather than in a document.

She is not left alone with it: Ashwin (who was in the measurement session) sits with her for the first run on a shared
call, then she operates every session herself and her name is on the records. Pranav reviews the PRs and is the fallback
when a run fails.

**V1 (primary) Variance study.** 6 configurations × 3 repeats on llama-3b: single-GPU b16 s512, TP2×PP1 b16 s512,
TP1×PP2 m=1/4/8 b16 s512, TP2×PP1 b16 s512 32 new tokens.
- Output: `results/variance/r1..r3/raw.jsonl` + `results/variance/README.md` (owner, Kaggle account, session start/end,
  commit hash) + a mean ± std / CV table in `results/variance/plots/`.
- Report change: error bars in §5.1, and the "single run per configuration" limitation replaced by the measured CV.

**V2 (secondary) Decode sweep.** New tokens 32 and 128 at batch 1/8/32 for single-GPU, TP2×PP1, TP1×PP2 m=2 →
`results/decode/`. Report change: one table of TPOT/latency by generation length (§5.1).

**V3 (secondary, after V1) Demo.** Kaggle session with `launchers/serve.sh` and the dashboard on the real `results/`,
screen-record 2–3 minutes (readiness → results → scaling chart), write `docs/demo.md` with the link and exact commands.

Files she owns: `results/variance/**`, `results/decode/**`, `docs/demo.md`. She does not edit `docs/report.md` (Pranav
merges her text verbatim under her name) and does not touch `results/realmodel/**`, `results/optim/**` or `results/full/**`.

Acceptance: every new record produced by `bench/`, seeds and environment recorded by `common/envinfo.py`, and the numbers
in the report regenerated from the files rather than typed from memory.

### Ashwin V S — optimisation experiments (GPU, ~7 h)
He was in the measurement session and can change the code, so he owns the week-9 question: does the optimisation we already
wrote actually pay off on this hardware? The real-model run belongs to Gauree now, so this lane is one experiment, and it
is the one that needs code.

**O1 (primary) Optimisation arms.** Same model and workload as Gauree's real-model run (TinyLlama-1.1B, fp16, b8 s128,
32 new tokens), four arms: baseline, `--pp-scatter`, tuned
micro-batch count, and (only if justifiable) bucketed all-reduce or comm/compute overlap in `pp/pipeline.py` /
`tp/layers.py`.
- Output: `results/optim/raw.jsonl`, delta table (tok/s, comm fraction, peak memory per GPU).
- Report change: §6.2 "what the optimisation bought, and what it did not". Negative results are reported as such.

**O2 (secondary) Planner calibration.** From measured peak memory across `results/*/raw.jsonl`, compute the real
activation/context overhead per shape; update the 25 % headroom default in `bench/plan.py`, pin the measured points in
`tests/test_plan.py`, note the calibration in decision D11.

Files he owns: `results/optim/**`, `bench/plan.py`, `tests/test_plan.py`, plus `pp/pipeline.py` / `tp/layers.py` behind a
flag. He does not edit `docs/report.md`, does not re-run `results/full/**` (that baseline is closed), and does not touch
`results/realmodel/**`, `results/variance/**` or `results/decode/**`.

Acceptance: identical model/workload/seeds across arms; ≥ 3 repeats on the best 3 configurations; no speedup claimed
without a baseline measured in the same session; no change to `bench/plan.py` behaviour without a test.

### Gauree Hatkar — real-model scaling and interconnect (GPU + no GPU, ~10 h)
She was in the measurement session, so she owns both reading the numbers we have and the one new measurement that needs no
code changes: the same model with real weights, on her own Kaggle account.

**R1 (primary, GPU) Real-model scaling.** TinyLlama-1.1B real HF weights (`models/hf_loader.py`), TP2×PP1 and TP1×PP2 with
m ∈ {1,2,4}, batch {1,8,16}, seq {128,512}, 32 new tokens → `results/realmodel/raw.jsonl` + `README.md` naming the
operator, the Kaggle account and the session.
- This is a run, not a rewrite: copy `notebooks/gpu_run_2gpu.ipynb`, pass the §2.1 day-one check first, then the sweep.
- Report change: §5.4 "real weights vs random weights", saying where the two disagree and why (weight layout, real
  attention shapes). She writes that section; Pranav merges it.

**G1 (secondary) Interconnect analysis.** From `results/full/comm.jsonl` and `results/nvidia_lab/`:
- record link generation/width (`nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current`) and put achieved
  vs theoretical bandwidth beside the measured 4.0 GB/s all-reduce / 9.6–10.0 GB/s P2P;
- add the message-size roofline (62 µs latency floor vs the bandwidth asymptote) and say where each regime binds;
- add a short **clearly labelled projection** for NVLink (measured PCIe curve + published NVLink bandwidth), marked
  "projection, not measurement" in the report and the dashboard copy. No NVLink number without that label.
- Output: `docs/interconnect-analysis.md` (her file) and a proposed §6 replacement text for Pranav to merge.

**G3 (secondary) Hardware-gap note, closed as unavailable.** One page: which 6 tests skip, what TP2×PP2 and NVLink-vs-PCIe would add, exact
commands (`pytest tests/test_gpu_nccl.py -q`, `python bench/run_all.py --gpus 4 ...`, `launchers/profile_nsys.sh 2 1`),
estimated GPU-hours (≈ 3 h for the TP=4 grid, ≈ 1 h for the link pairs) — written as the limitation, not as a promise. The
NVIDIA Lab slot was one-time and is gone, so unless the client supplies a 4-GPU or NVLink machine these stay `needs-gpu`
for good; say so instead of planning runs we cannot do. Hand it to Pranav for the report and the client email.

Files she owns: `docs/interconnect-analysis.md`, `results/realmodel/**`. She proposes report text but does not commit to
`docs/report.md`; she does not touch `results/optim/**`, `results/variance/**` or `results/decode/**`.

Acceptance: real-weight records exist with provenance; every number traceable to a record; the projection labelled
everywhere it appears.

### Pranav Samal — delivery: report, CI, client loop (no GPU, ~9 h)
He has already run the programme end to end, so he turns the records into the deliverable: CI, the final report, the client
loop. GPU-free by design; every number in it comes from the other three's files.

**D1 (primary, start immediately) CI + coverage.** GitHub Actions: `pip install -r requirements.txt && pytest tests -q`
(CPU, gloo) and `cd frontend && npm ci && npm test && npm run build`. Add tests for `frontend/api/[...path].js` (route
parsing, read-only 501 for writes, snapshot shape) and for `scripts/bundle_results.py` (dedupe + counts). Keep
`tests/test_traceability.py` honest when statuses change.

**D2 (primary) Report finalisation.** Abstract/executive summary, related work (Megatron-LM TP, GPipe/1F1B PP,
vLLM/PagedAttention, DeepSpeed-Inference), conclusions, a recommendation table ("PCIe pair → PP with many micro-batches;
NVLink pair → TP; model > 1 GPU → whichever TP/PP split fits"), limitations rewritten from what was actually closed,
embedded figures, PDF export (`bench/make_report.py` + pandoc or the dashboard's Report tab).
Merge the sections the other three hand over **verbatim**, with their names on them — he edits style and flow, he does not
rewrite their numbers.

**D3 (secondary) Client/mentor loop.** Send `docs/open-questions.md` (10 questions) plus Gauree's hardware ask; fill in
the answers; update `docs/decisions.md` (D1, D2, D5, D7, D8, D9, D10).

**D4 (secondary) Doc consistency.** `docs/week-by-week.md` Week 10 row, `docs/dashboard.md`, `docs/runbook.md`, README —
after the others land.

Files he owns: `docs/report.md`, `.github/workflows/**`, `docs/open-questions.md`, `docs/decisions.md`,
`frontend/api/test/**`. He does not edit `results/**` at all, and does not edit `docs/interconnect-analysis.md`.

Acceptance: CI green on `main`; no number in the report that is not in `results/`; open-questions table filled or marked
"asked, awaiting reply".

## 3. Order and dependencies

| Day | Anushka | Ashwin | Gauree | Pranav |
|---|---|---|---|---|
| 0 | day-one check (§2.1) on a shared call with Ashwin | – | day-one check (§2.1) — her run comes later in the week | – |
| 1 | V1 first repeat (3 configs) | O1 arm design + code flag | R1 run 1 | D1 CI, D4 doc fixes |
| 2 | V1 repeats 2–3 | O1 baseline + pp-scatter | R1 run 2 | D3 send questions, D2 abstract |
| 3 | V2 decode sweep | O1 arms 3–4 | R1 run 3 + §5.4 text | D2 related work |
| 4 | V1/V2 numbers + section text | O1 repeats, O2 headroom fit | G1 projection text | D2 merge sections |
| 5 | V3 demo recording | O1 analysis, §6.2 text | G3 limitation note | D2 final merge + PDF |

Coordination rules
- Kaggle gives **30 GPU-hours per week per account** and **9 h per session**: Anushka, Ashwin and Gauree run on their own
  accounts, so their quota is separate and nobody is queueing; keep each run under ~2 h and write to a distinct `--out` so a
  timeout costs one repeat.
- Every GPU result is merged as JSONL plus the session log and a `README.md` naming the operator; afterwards refresh the
  dashboard with `python scripts/bundle_results.py` then
  `cd frontend && vercel deploy --prod --yes --project mgpu-results-dashboard`.
- One PR per item, titled with the item id and the owner (`R1 real-model scaling — Gauree`), so credit is one `git log`
  away.
- Cross-review: Pranav reviews Anushka's and Gauree's GPU PRs and Ashwin's optimisation PR (he has run the pipeline before),
  Gauree reviews Pranav's report PR, Anushka reviews Gauree's analysis PR. A reviewer's name goes in the PR, never in the artifact — reviewers are not authors.
- If something slips, reassign it **openly in this file** with the date. Silent takeover of another person's task is
  exactly what starts disputes, so it is not allowed.

## 4. What "finished" means for this hand-over

- Anushka: variance, decode and demo records exist with provenance, CV replaces the n = 1 caveat, demo recorded.
- Gauree: real-weight records exist and §5.4 cites them, plus achieved-vs-theoretical interconnect numbers and a labelled
  projection.
- Ashwin: optimisation records and a calibrated planner exist, §6.2 cites them.
- Pranav: report PDF exists, CI green, all 10 client questions answered or marked awaiting reply, docs agree with code.
- Still open and correctly labelled hardware-gated: TP = 4, TP2 × PP2, NVLink-vs-PCIe measurement, Nsight profiling.
  They stay in the limitations and in `docs/traceability.md` with `needs-gpu` — the honest end state, not a gap in the work.
