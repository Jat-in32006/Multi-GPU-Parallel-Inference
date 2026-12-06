# Gauree Hatkar — real-weight run and interconnect analysis

You were in the measurement session, so you own both reading the numbers we already have and the one new measurement that
needs no code: the same model with **real weights** on your own Kaggle account.

Read [`README.md`](README.md) first (preflight, Kaggle settings, day-one check). Budget: ~6 h GPU + ~4 h local.

---

## R1 (primary, GPU) Real-model scaling — the tables use random weights

`docs/report.md` §5 scales `llama-3b` with **random weights**; only §7 uses a real checkpoint, and only for the library
comparison. So the scaling story has never been checked on real weights. You check it.

Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (real Llama architecture), fp16, 32 new tokens.
**Kaggle Settings → Internet must be On** (it downloads the checkpoint) — this is the one run that needs the network.

```bash
# see the grid before committing an hour to it
python bench/run_all.py --gpus 2 --arch llama --model-path TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --dtype fp16 --batch 8 --seq 512 --batch-sweep 1 8 16 --seq-sweep 128 512 \
    --micro 1 2 4 --new-tokens 32 --skip tests libs --out results/realmodel --label realmodel --dry-run

# then the real run
python bench/run_all.py --gpus 2 --arch llama --model-path TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --dtype fp16 --batch 8 --seq 512 --batch-sweep 1 8 16 --seq-sweep 128 512 \
    --micro 1 2 4 --new-tokens 32 --skip tests libs --out results/realmodel --label realmodel
```

If the grid is too long for one 9-hour session, trim `--batch-sweep`/`--seq-sweep` and say in the README which shapes you
kept. Do not silently drop a failing configuration: `run_all` logs the failure and moves on; copy that line into the
README and keep the session log.

**Hand over:** `results/realmodel/README.md` (name, Kaggle account, session start/end, commit hash, exact command,
download source of the weights), the session log, and the §5.4 text: real weights vs random weights — where the numbers
agree, where they differ (weight layout, real attention shapes, GQA), and what you would not conclude from one run.
Pranav merges that text verbatim under your name.

## G1 (secondary, no GPU) Interconnect analysis

Everything here is arithmetic on records we already have; one Kaggle cell supplies the link width.

1. **Link width** — one cell in your R1 session (or any Kaggle session, ~1 minute):
   ```bash
   nvidia-smi --query-gpu=name,pcie.link.gen.current,pcie.link.width.current --format=csv > results/realmodel/pcie.txt
   cat results/realmodel/pcie.txt
   ```
   Per-lane theoretical bandwidth (each direction): PCIe 3.0 ≈ 0.985 GB/s, 4.0 ≈ 1.97 GB/s, 5.0 ≈ 3.94 GB/s. Multiply by
   the lane count you measured; that is the ceiling.
2. **Achieved vs theoretical.** From `results/full/comm.jsonl` (label `all2`, world 2, fp16): all-reduce bus bandwidth
   reaches 4.04 GB/s at 256 MiB, P2P 9.63 GB/s (0→1) and 10.02 GB/s (1→0). Put both next to the ceiling and state the %:
   that % is the answer to "is the PCIe path the bottleneck, or are we".
3. **Roofline.** The latency floor is ~56–62 µs below 64 KiB, and bandwidth dominates above ~4 MiB. Compute the crossover
   (latency × bandwidth) and say which regime the report's workloads fall in — b8 s128 all-reduces are small and
   latency-bound, b16 s2048 are bandwidth-bound. This is why TP=2 loses at small batch.
4. **NVLink projection — labelled, never measured.** With `docs/report.md` §6 open: replace the measured bandwidth
   asymptote with ~70 % of the published NVLink bandwidth for the SXM part you name, keep the message sizes and ignore the
   lower NVLink latency floor. Say explicitly that this is a **projection, not a measurement**, that it is a lower bound on
   the speedup (it ignores the latency gain), and that no NVLink hardware was available to us (T4, one-time L40S, gone).
   No NVLink number may appear anywhere without that label — including the dashboard copy.
5. **Regenerate the plots** so the report's figures match the text:
   ```bash
   python bench/analyze_comm.py results/full/comm.jsonl --out results/full/plots
   ```

**Hand over:** `docs/interconnect-analysis.md` (yours, self-contained: tables, formulas, the labelled projection) and a
proposed §6 replacement text for Pranav to merge. Acceptance: every number traceable to `results/full/comm.jsonl`,
`results/full/env.json` or `results/realmodel/pcie.txt`; the word "projection" next to every NVLink figure.

## G2 (secondary, no GPU) Hardware limitation note

One page, for Pranav's limitations section and the client email: which six tests skip (`pytest tests/test_gpu_nccl.py -q`
prints "needs 4 GPUs"), what TP=4 / TP2×PP2 and NVLink-vs-PCIe would have added, the exact commands someone with the
hardware would run (`python bench/run_all.py --gpus 4 ...`, `launchers/profile_nsys.sh 2 1`), and the estimated 3 h + 1 h.
Write it as a closed limitation — the NVIDIA lab slot was one-time and the free tier gives 2 GPUs — not as planned work.

---

## Boundaries

You own `results/realmodel/**` and `docs/interconnect-analysis.md`. You do not edit `docs/report.md` (Pranav merges your
text under your name), `results/optim/**` or `bench/plan.py` (Ashwin), `results/variance/**` / `results/decode/**`
(Anushka), or the closed baseline `results/full/**`. PRs: `R1 real-model scaling — Gauree`, `G1 interconnect analysis —
Gauree`, `G2 hardware limitation note — Gauree`. Never produce an NVLink number without the projection label.
