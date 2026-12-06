# Anushka More — reproducibility and demo

You have not run a session yet, so this is the running lane: you take commands that already produced numbers and prove
they reproduce, then you record the demo. No new code. You operate every session yourself and your name goes on the
records.

Read [`README.md`](README.md) first (preflight, Kaggle settings, day-one check). Ashwin sits with you on the first run on a
shared call; after that it is yours. Pranav reviews your PRs and is the fallback if a run fails.

Budget: ~12 h on your own Kaggle account, spread over 3 sessions. Work in this order.

---

## V1 (primary) Variance study — is the existing table reproducible?

Every table in `docs/report.md` is currently n = 1, and the report itself says differences below ~5 % must not be read as
real. You fix that for the configurations the report actually uses.

**Configurations** (llama-3b, fp16, batch 16, seq 512), three repeats each:

| # | System | Command shape |
|---|---|---|
| 1 | single GPU, HF path | `torchrun --nproc_per_node=1 ... --impl hf` |
| 2 | TP2 × PP1 | `--tp 2 --pp 1` |
| 3–5 | TP1 × PP2, m = 1 / 4 / 8 | `--tp 1 --pp 2 --micro-batches N` |
| 6 | TP2 × PP1, 32 new tokens | `--tp 2 --pp 1 --new-tokens 32` |

**Run it** (paste in one notebook cell; ~25–35 min per repeat):

```bash
for r in 1 2 3; do
  mkdir -p "results/variance/r$r"
  torchrun --standalone --nproc_per_node=1 bench/run_bench.py --impl hf --arch llama --preset llama-3b \
      --dtype fp16 --batch 16 --seq 512 --out "results/variance/r$r/raw.jsonl"
  torchrun --standalone --nproc_per_node=2 bench/run_bench.py --impl parallel --arch llama --preset llama-3b \
      --dtype fp16 --batch 16 --seq 512 --tp 2 --pp 1 --out "results/variance/r$r/raw.jsonl"
  for m in 1 4 8; do
    torchrun --standalone --nproc_per_node=2 bench/run_bench.py --impl parallel --arch llama --preset llama-3b \
        --dtype fp16 --batch 16 --seq 512 --tp 1 --pp 2 --micro-batches "$m" --out "results/variance/r$r/raw.jsonl"
  done
  torchrun --standalone --nproc_per_node=2 bench/run_bench.py --impl parallel --arch llama --preset llama-3b \
      --dtype fp16 --batch 16 --seq 512 --tp 2 --pp 1 --new-tokens 32 --out "results/variance/r$r/raw.jsonl"
done
```

If a repeat is cut off by the 9-hour limit, keep the completed ones and run the rest in a fresh session into `r4/`.

**Aggregate.** Write `results/variance/summarise.py` (yours): read `r1..r3/raw.jsonl`, group by
`(system, config.tp, config.pp, config.micro_batches, config.new_tokens)`, print mean, std and CV of `metrics.tokens_per_s`.
Commit it with the results so anyone can rerun the table.

**Hand over:** `results/variance/README.md` (name, Kaggle account, session start/end, commit hash, the exact loop above),
`results/variance/plots/summary.md` with the mean ± std table, and the §5.1 text with error bars. Acceptance: three
repeats per row, CV stated per row; if CV > 5 %, say so in the text instead of hiding it.

## V2 (secondary) Decode-length sweep — 128 tokens is unmeasured

`docs/report.md` only measured 32 new tokens. Run generation length 32 and 128 at batch 1, 8 and 32 for TP2×PP1 and
TP1×PP2 m = 2, plus the single-GPU anchor at batch 8:

```bash
mkdir -p results/decode
for nt in 32 128; do
  torchrun --standalone --nproc_per_node=2 bench/run_bench.py --impl parallel --arch llama --preset llama-3b \
      --dtype fp16 --batch 8 --seq 512 --new-tokens "$nt" --tp 2 --pp 1 --out results/decode/raw.jsonl
  torchrun --standalone --nproc_per_node=2 bench/run_bench.py --impl parallel --arch llama --preset llama-3b \
      --dtype fp16 --batch 8 --seq 512 --new-tokens "$nt" --tp 1 --pp 2 --micro-batches 2 --out results/decode/raw.jsonl
done
# repeat the block above with --batch 1 and --batch 32 for the two parallel systems
torchrun --standalone --nproc_per_node=1 bench/run_bench.py --impl hf --arch llama --preset llama-3b \
    --dtype fp16 --batch 8 --seq 512 --new-tokens 32 --out results/decode/raw.jsonl
```

**Hand over:** `results/decode/README.md` + one table of latency/TPOT by generation length for §5.1, and two sentences on
what changes between 32 and 128 tokens. No commentary about numbers you did not measure.

## V3 (secondary) Demo

The dashboard already renders real results without a backend, so this needs no GPU:

```bash
cd frontend && npm ci && npm run dev        # open the printed 127.0.0.1 URL
```

Record 2–3 minutes: the Results tab with the Kaggle collection, the scaling chart, the Definition-of-done checklist, then
the NVIDIA Lab collection switch. Add 2–3 screenshots of your Kaggle session (the correctness gate passing and one
benchmark running) so the demo shows a real GPU run next to the real data.

**Hand over:** `docs/demo.md` with the video link, the commands above, and one line per screen of what it shows.

---

## Boundaries

You own `results/variance/**`, `results/decode/**`, `docs/demo.md`. You do **not** edit `docs/report.md` (Pranav merges
your text verbatim under your name), `results/realmodel/**` (Gauree), `results/optim/**` (Ashwin), or the closed baseline
in `results/full/**`. If something breaks, paste the log in the PR — never patch someone else's record or invent a number.
