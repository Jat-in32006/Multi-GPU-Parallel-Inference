# Your assignments — start here

Four of us, four files. Open the one with your name, follow it top to bottom, and open a PR when the item is done.

| Who | File | GPU needed |
|---|---|---|
| Anushka More | [anushka-more.md](anushka-more.md) | Kaggle 2 × T4 (variance, decode) — demo needs none |
| Ashwin V S | [ashwin-vs.md](ashwin-vs.md) | Kaggle 2 × T4 (optimisation) + no-GPU planner work |
| Gauree Hatkar | [gauree-hatkar.md](gauree-hatkar.md) | Kaggle 2 × T4 (real-weight run) + no-GPU analysis |
| Pranav Samal | [pranav-samal.md](pranav-samal.md) | none |

The plan and the reasoning behind the split: [`../remaining-work-split.md`](../remaining-work-split.md). Who owns which
path, and how authorship is proven: [`../credits.md`](../credits.md).

## Common preflight (everyone, once)

```bash
git clone https://github.com/Jat-in32006/Multi-GPU-Parallel-Inference.git
cd Multi-GPU-Parallel-Inference
git checkout main && git pull
pip install -r requirements.txt          # torch is already in the Kaggle image; this adds the rest
pytest tests -q                          # optional on CPU: several minutes, 1–4 gloo processes per case
```

### GPU access — read this before booking anything

- **Kaggle "GPU T4 x2" from your own account is the only GPU left.** The NVIDIA Lab slot was a one-time grant and is not
  coming back.
- Per account: **30 GPU-hours per week**, **9-hour session limit**, **max 2 concurrent sessions**. Stop the session when a
  run ends — an idle session burns the weekly quota.
- In the notebook: **Settings → Accelerator = GPU T4 x2** and **Settings → Internet = On** (off by default; needed to
  clone the repo and, for Gauree, to download real weights).
- A Kaggle notebook **cannot serve a port to the outside**. Do not plan a demo around "open the dashboard from Kaggle".
- Hardware that does not exist here: 4 GPUs, NVLink, Nsight profiling permission. TP=4, TP2×PP2, NVLink-vs-PCIe and nsys
  are **out of scope** — they are written up as limitations, not run.

### Day one on Kaggle, before any experiment (~30 min)

```bash
python -c "import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))"   # 2 Tesla T4
pytest tests/test_gpu_nccl.py -q          # correctness gate: 4 passed, 6 skipped ("needs 4 GPUs")
python bench/run_bench.py --help          # read the flags before a real run
torchrun --standalone --nproc_per_node=2 bench/run_bench.py --arch llama --preset llama-3b --dtype fp16 \
    --tp 2 --pp 1 --batch 2 --seq 128 --new-tokens 4 --out results/smoke_<yourname>/raw.jsonl
```

The last command finishes in minutes and writes one record. If it fails, paste the log in your PR — do not "fix it
quietly", and never edit a record you did not produce. Delete the smoke directory once it works.

## Rules for everyone

- **One PR per item**, titled `V1 variance study — Anushka`, `R1 real-model scaling — Gauree`, and so on.
- Write only under the paths listed in your file. Need a change elsewhere? Comment on the PR, don't edit it.
- Every new directory under `results/` gets a `README.md` with: your name, the Kaggle account, session start/end, the
  commit hash, and the exact commands. That file is your proof of authorship.
- Second runs of the same config get their own `results/<study>/r2/` — never append over an existing record.
- No number goes into a document unless it is in `results/`. No estimated or "should be about" numbers, ever.
- Hand your report text to Pranav as a PR comment or a file in your own area; he pastes it verbatim under your name.
- Keep raw logs: `results/<study>/session.log` (the notebook output saved as a file is enough).
