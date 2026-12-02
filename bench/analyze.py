"""Turn raw JSONL results into tables and plots (PDF s6 metrics, s9 scaling curves).

  python bench/analyze.py results/sweep_large.jsonl --out results/plots

Scaling efficiency = (tokens/s of config / tokens/s of the single-GPU baseline) / GPUs, where the baseline is the
record with the same preset/batch/seq/new_tokens/dtype/label and gpus == 1 (prefer system own-reference).
Records without a matching baseline are plotted without efficiency. Nothing is invented: missing data stays missing.
"""
import argparse
import collections
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _legend(ax):
    if ax.get_legend_handles_labels()[0]:
        ax.legend()


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return rows


def key(r):
    c = r["config"]
    return (c["preset"], c["batch"], c["seq"], c["new_tokens"], c["dtype"], r.get("label", ""))


def wkey(r):
    """Workload key WITHOUT the label: baselines are matched to grid runs of the same workload even if labelled differently."""
    return key(r)[:5]


def wtext(r):
    c = r["config"]
    mode = f'{c["new_tokens"]} new tokens' if c["new_tokens"] else "prefill"
    return f'{c["preset"]} b{c["batch"]} s{c["seq"]} {mode} {c["dtype"]}'


def name(r):
    c = r["config"]
    if r["system"] in ("deepspeed", "vllm"):
        return f'{r["system"]} TP{c["tp"]}' + (f'xPP{c["pp"]}' if c["pp"] > 1 else "")
    if r["system"] == "own-reference":
        return "single-GPU ref"
    if r["system"] == "hf-single":
        return "single-GPU HF"
    return f'TP{c["tp"]}xPP{c["pp"]}' + (f' m={c["micro_batches"]}' if c["pp"] > 1 else "")


def best_per_config(rows):
    """For each (system, tp, pp, workload) keep the micro-batch setting with the highest throughput."""
    best = {}
    for r in rows:
        c = r["config"]
        k = key(r) + (r["system"], c["tp"], c["pp"])
        if k not in best or r["metrics"]["tokens_per_s"] > best[k]["metrics"]["tokens_per_s"]:
            best[k] = r
    return list(best.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="results/plots")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in load(a.inputs) if "config" in r]  # skips comm-microbench records
    if not rows:
        raise SystemExit("no records")

    base = {}
    for r in rows:
        if r["config"]["gpus"] == 1 and r["system"] in ("own-reference", "hf-single", "own-parallel"):
            k = wkey(r)
            if k not in base or r["system"] in ("own-reference", "hf-single"):
                base[k] = r["metrics"]["tokens_per_s"]

    lines = ["| workload | system | GPUs | tokens/s | scaling eff. | latency mean (s) | comm frac | bubble measured / theory | max weights/GPU (GB) | peak mem/GPU (GB) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(best_per_config(rows), key=lambda r: (key(r), r["config"]["gpus"], name(r))):
        c, m = r["config"], r["metrics"]
        b = base.get(wkey(r))
        eff = (m["tokens_per_s"] / b) / c["gpus"] if b else None
        wb = max(m["weight_bytes_per_gpu"]) / 1e9 if m.get("weight_bytes_per_gpu") else float("nan")
        pk = [x for x in (m.get("peak_mem_bytes_per_gpu") or []) if x]
        bub = m.get("bubble_measured_idle_frac")
        lines.append(f'| {wtext(r)} | {name(r)} | {c["gpus"]} | {m["tokens_per_s"]:.1f} | '
                     f'{"n/a" if eff is None else f"{eff:.2f}"} | {m["latency_s_mean"]:.4f} | '
                     f'{m.get("comm_fraction_mean", 0):.2f} | '
                     f'{"n/a" if bub is None else f"{bub:.2f} / {m.get("bubble_theoretical", 0):.2f}"} | '
                     f'{wb:.2f} | {"n/a" if not pk else f"{max(pk) / 1e9:.2f}"} |')
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    groups = collections.defaultdict(list)
    for r in best_per_config(rows):
        groups[key(r)].append(r)

    for k, rs in groups.items():
        tag = "_".join(str(x) for x in k if x != "") .replace("/", "-")
        rs = sorted(rs, key=lambda r: (r["config"]["gpus"], name(r)))
        # throughput + efficiency
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for kind, mark in [("TP only", lambda c: c["pp"] == 1), ("PP only", lambda c: c["tp"] == 1),
                           ("TP x PP", lambda c: c["tp"] > 1 and c["pp"] > 1)]:
            pts = [(r["config"]["gpus"], r["metrics"]["tokens_per_s"], r) for r in rs
                   if r["system"] == "own-parallel" and mark(r["config"])]
            if pts:
                ax[0].plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=kind)
                b = base.get(k[:5])
                if b:
                    ax[1].plot([p[0] for p in pts], [(p[1] / b) / p[0] for p in pts], "o-", label=kind)
        for lib in ("deepspeed", "vllm"):
            pts = [(r["config"]["gpus"], r["metrics"]["tokens_per_s"]) for r in rs if r["system"] == lib]
            if pts:
                ax[0].plot(*zip(*pts), "s--", label=lib)
        ax[0].set(xlabel="GPUs", ylabel="tokens/s", title="Throughput"); _legend(ax[0])
        ax[1].set(xlabel="GPUs", ylabel="scaling efficiency", title="Scaling efficiency (1.0 = linear)"); ax[1].axhline(1, ls=":", c="gray")
        _legend(ax[1])
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"scaling_{tag}.png"), dpi=130); plt.close(fig)

        # communication fraction + memory per GPU
        own = [r for r in rs if r["system"] == "own-parallel"]
        if own:
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            labels = [name(r) for r in own]
            ax[0].bar(labels, [r["metrics"]["comm_fraction_mean"] for r in own]); ax[0].set(ylabel="fraction of time", title="Communication time fraction")
            ax[1].bar(labels, [max(r["metrics"]["weight_bytes_per_gpu"]) / 1e9 for r in own]); ax[1].set(ylabel="GB", title="Weight memory per GPU (max over ranks)")
            for x in ax: x.tick_params(axis="x", rotation=60)
            fig.tight_layout(); fig.savefig(os.path.join(a.out, f"comm_mem_{tag}.png"), dpi=130); plt.close(fig)

    # bubble vs micro-batches (all pipeline records)
    pp_rows = [r for r in rows if r["system"] == "own-parallel" and r["config"]["pp"] > 1
               and r["metrics"].get("bubble_measured_idle_frac") is not None]
    if pp_rows:
        fig, ax = plt.subplots(figsize=(6, 4))
        by = collections.defaultdict(list)
        for r in pp_rows:
            by[(r["config"]["tp"], r["config"]["pp"], key(r))].append(r)
        for (tp, pp, _), rs in by.items():
            rs = sorted(rs, key=lambda r: r["config"]["micro_batches"])
            ms = [r["config"]["micro_batches"] for r in rs]
            ax.plot(ms, [r["metrics"]["bubble_measured_idle_frac"] for r in rs], "o-", label=f"measured TP{tp}xPP{pp}")
            ax.plot(ms, [r["metrics"]["bubble_theoretical"] for r in rs], ":", label=f"theory PP{pp}")
        ax.set(xlabel="micro-batches", ylabel="idle fraction", title="Pipeline bubble"); ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, "bubble.png"), dpi=130); plt.close(fig)
    print(f"plots written to {a.out}")


if __name__ == "__main__":
    main()
