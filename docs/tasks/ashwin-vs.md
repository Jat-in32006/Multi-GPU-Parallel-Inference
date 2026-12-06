# Ashwin V S — optimisation experiments and planner calibration

You were in the measurement session and you can change code, so you own the week-9 question the report cannot answer yet:
**does the optimisation we already wrote actually pay off on this hardware?** One GPU item, one no-GPU item.

Read [`README.md`](README.md) first (preflight, Kaggle settings, day-one check). Budget: ~7 h GPU + ~2 h local.

---

## O1 (primary, GPU) Optimisation arms

Four arms, same model and workload, so the only difference is the thing being tested. Model `llama-3b`, fp16, batch 16,
seq 512 (the shapes §5.1 already reports, so the arms are comparable to the published table).

| Arm | What it tests | Flag |
|---|---|---|
| 1 | baseline: TP1 × PP2, m = 4 | — |
| 2 | scatter/gather pipeline optimisation | `--pp-scatter` |
| 3 | more micro-batches than 4 | `--micro-batches 8` |
| 4 | TP2 × PP1 baseline, for the bucketed all-reduce comparison | `--tp 2 --pp 1` |

```bash
mkdir -p results/optim
for rep in 1 2; do
  torchrun --standalone --nproc_per_node=2 bench/run_bench.py --impl parallel --arch llama --preset llama-3b \
      --dtype fp16 --batch 16 --seq 512 --tp 1 --pp 2 --micro-batches 4 \
      --label "arm1-baseline-r$rep" --out results/optim/raw.jsonl
  torchrun --standalone --nproc_per_node=2 bench/run_bench.py --impl parallel --arch llama --preset llama-3b \
      --dtype fp16 --batch 16 --seq 512 --tp 1 --pp 2 --micro-batches 4 --pp-scatter \
      --label "arm2-scatter-r$rep" --out results/optim/raw.jsonl
  torchrun --standalone --nproc_per_node=2 bench/run_bench.py --impl parallel --arch llama --preset llama-3b \
      --dtype fp16 --batch 16 --seq 512 --tp 1 --pp 2 --micro-batches 8 \
      --label "arm3-m8-r$rep" --out results/optim/raw.jsonl
  torchrun --standalone --nproc_per_node=2 bench/run_bench.py --impl parallel --arch llama --preset llama-3b \
      --dtype fp16 --batch 16 --seq 512 --tp 2 --pp 1 \
      --label "arm4-tp2-r$rep" --out results/optim/raw.jsonl
done
```

**Arm 5, only if you actually implement it:** bucketed all-reduce (one collective per layer group instead of one per
tensor) or comm/compute overlap, behind a flag, with a test in `tests/`. If you implement it, run it exactly like the
others and compare against arm 4. If you do not, write "attempted, not implemented" in the report — do **not** claim a
speedup you did not measure.

**Analysis.** With two repeats per arm, report mean tok/s, mean comm fraction (`metrics.comm_fraction_mean`), mean peak
bytes per rank, and the delta versus arm 1 (or arm 4 for arm 5). Two repeats is enough to say "no effect" when the
difference is under the run-to-run spread Anushka is measuring in `results/variance/` — cite her CV when you use it.

**Hand over:** `results/optim/README.md` (name, account, session, commit, exact commands), `results/optim/plots/summary.md`,
and the §6.2 text: what the optimisation bought, what it did not, and on which shapes. Negative results stay in.

## O2 (secondary, no GPU) Planner calibration

`bench/plan.py` assumes **25 % memory headroom** over weights for activations and CUDA context (decision D11). The
measured records can replace that guess.

1. Inspect what the records carry:
   ```bash
   python - <<'PY'
   import json, glob
   r = json.loads(open(sorted(glob.glob('results/autopilot/scaling/raw.jsonl'))[0]).readline())
   print(r['config']); print(sorted(r['metrics'])); print(r['metrics'].get('per_rank', [{}])[0].keys())
   PY
   ```
2. For every record with a weight footprint, compute measured peak / weights per GPU. Group by model shape and
   activation size (batch × seq). That ratio, not 25 %, is the real overhead.
3. Update the default in `bench/plan.py`, pin 3–4 measured points in `tests/test_plan.py`, and record the calibration in
   `docs/decisions.md` D11.
4. Sanity check: `python bench/plan.py --help`, then a run on a shape you have data for — the plan must not claim a
   configuration fits when the measured peak says it does not.

**Hand over:** the diff, the new test, and two sentences in the PR saying which measured points drove the new number.

---

## Boundaries

You own `results/optim/**`, `bench/plan.py`, `tests/test_plan.py`, and `pp/pipeline.py` / `tp/layers.py` **only** behind a
new flag (keep existing behaviour intact — the published numbers depend on it). You do not edit `docs/report.md` (Pranav
merges your text under your name), `results/realmodel/**` (Gauree), `results/variance/**`, `results/decode/**` (Anushka),
or re-run the closed baseline in `results/full/**`. One PR per item, titled `O1 optimisation arms — Ashwin` and
`O2 planner calibration — Ashwin`.
