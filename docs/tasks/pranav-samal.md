# Pranav Samal — report, CI, client loop

You have already run the programme end to end, so you turn the records into the deliverable. No GPU needed: every number
in this lane comes from the others' files.

Read [`README.md`](README.md) first. Budget: ~9 h, spread so D1 starts on day 1 (nothing waits on a GPU).

---

## D1 (primary, start immediately) CI and coverage

Nothing currently runs the test suite automatically, so a broken traceability table or a broken build can land on `main`.

1. `.github/workflows/ci.yml` — two jobs:
   - **python** on `ubuntu-latest`, Python 3.11: `pip install -r requirements.txt`, then `pytest tests -q` (these are
     gloo/CPU tests; several minutes — that is expected).
   - **frontend** on `ubuntu-latest` with `actions/setup-node`: `cd frontend && npm ci && npm test && npm run build`.
2. Two gaps to close with tests:
   - `frontend/api/[...path].js` — route parsed from `req.url` (Vercel leaves `req.query.path` empty for catch-all
     functions), read-only routes, a write returns 501, and `api/_data/snapshot.json` has the expected shape. Put the test
     under `frontend/api/test/`.
   - `scripts/bundle_results.py` — running it twice must not duplicate records, and the counts it prints must match the
     JSONL it writes.
3. Make `tests/test_traceability.py` fail if a `verified-gpu` row points at a results file that does not exist. That is the
   cheapest guard against a status drifting ahead of the evidence.

Acceptance: CI green on `main`, and a deliberately broken commit (e.g. a bad frontend import) turns it red. Do not weaken a
test to make CI pass; fix the cause.

## D2 (primary) Report finalisation

`docs/report.md` is a measurement log right now, not a report. It needs, in this order:

1. **Front matter** — title, team and ownership (from `docs/credits.md`), abstract of ~200 words stating the measured
   result (2× T4, PCIe, PP with many micro-batches wins on this link; TP higher throughput but 30–40 % communication).
2. **Related work** — Megatron-LM (TP), GPipe and 1F1B (PP scheduling), vLLM/PagedAttention, DeepSpeed-Inference. Two
   paragraphs, each saying what we reuse, what we wrote ourselves, and how that shows up in the numbers.
3. **Conclusions and recommendation table** — "PCIe pair → PP with many micro-batches; NVLink pair → TP (projection,
   §6); model larger than one GPU → whichever split fits, TP measured faster on the T4 pair."
4. **Limitations** — rewrite from what was actually closed: 2 GPUs, no NVLink, fp16 only, random-weight presets for §5
   (Gauree's §5.4 changes this), single run per config (Anushka's variance changes this), hardware that is now gone.
   Gauree's G2 note is the source for the last item.
5. **Figures** — embed from `results/full/plots/` and the new `results/<study>/plots/`; every figure needs a caption
   naming the file it came from.
6. **PDF** — `pandoc docs/report.md -o report.pdf --toc --number-sections` (or the dashboard's Report tab export).

**Merging rule:** Anushka, Ashwin and Gauree hand you text; you paste it **verbatim** under their name, editing style and
flow only. If a number looks wrong, ask them — do not correct it silently. Each merged section ends with
`*Section author: <name>; data: <results path>*`.

Acceptance: no number in the report that is not in `results/`, every section attributed, PDF in the repo.

## D3 (secondary) Client and mentor loop

Send `docs/open-questions.md` (all 10 are still empty) plus Gauree's hardware note, then fill in the answers:

```text
Q2 GPUs / interconnect (we measured 2 × T4, PCIe, no NVLink)
Q3 model (we used Llama-shaped presets and TinyLlama — is that acceptable?)
Q4 must PP scheduling be ours? (we wrote it; torch.distributed.pipelining is not used)
Q5 KV-cache generation in scope? (we measured both prefill and 32/128-token decode)
Q6 do the p.3 serving metrics apply? (TTFT/TPOT recorded, no p95 load sweep)
Q7 tolerance/dtype (D7 placeholders: fp32 1e-3, fp16 2e-2)
Q8 any scaling target?  Q9 budget/approval  Q10 evaluation criteria and demo format
Q1 access (closed: Kaggle free tier only)
```

Update `docs/decisions.md` (D1, D2, D5, D7, D8, D9, D10) with what they answer, and mark unanswered ones
"asked, awaiting reply" rather than leaving them blank.

## D4 (secondary) Docs consistency

After the others land: `docs/week-by-week.md` Week 10 row, `docs/dashboard.md` (offline vs hosted behaviour), `docs/runbook.md`,
README status block, and `docs/traceability.md` statuses. Also run the refresh chain after any new results:

```bash
python scripts/bundle_results.py
cd frontend && npm run build && vercel deploy --prod --yes --project mgpu-results-dashboard
```

---

## Boundaries and review duty

You own `docs/report.md`, `.github/workflows/**`, `docs/open-questions.md`, `docs/decisions.md`, `frontend/api/test/**`.
You do not edit `results/**` at all, or `docs/interconnect-analysis.md`.

You are also the reviewer for Anushka's and Gauree's GPU PRs and Ashwin's optimisation PR — you have run the pipeline, so
you are the one who can tell "the command was wrong" from "the hardware did not cooperate". Review comments go in the PR,
never into the artifact: reviewers are not authors. PRs: `D1 CI — Pranav`, `D2 report final — Pranav`, and so on.
