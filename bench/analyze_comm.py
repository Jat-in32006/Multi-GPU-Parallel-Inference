"""Plot comm_microbench results: all-reduce bus bandwidth/latency vs size, and the pairwise p2p bandwidth matrix.
  python bench/analyze_comm.py results/comm_*.jsonl --out results/plots"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="results/plots")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs = []
    for p in a.inputs:
        with open(p) as f:
            recs += [json.loads(l) for l in f if l.strip() and json.loads(l).get("system") == "comm-microbench"]
    if not recs:
        raise SystemExit("no comm-microbench records")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for r in recs:
        name = f'{r["label"] or "run"} (n={r["world"]})'
        xs = [x["bytes"] for x in r["allreduce"]]
        ax[0].plot(xs, [x["busbw_GBps"] for x in r["allreduce"]], "o-", label=name)
        ax[1].plot(xs, [x["latency_s"] * 1e6 for x in r["allreduce"]], "o-", label=name)
    for x, (yl, t) in zip(ax, [("bus bandwidth (GB/s)", "All-reduce bus bandwidth"), ("latency (us)", "All-reduce latency")]):
        x.set(xscale="log", yscale="log", xlabel="message bytes", ylabel=yl, title=t); x.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "allreduce.png"), dpi=130); plt.close(fig)
    for k, r in enumerate(recs):
        n = r["world"]
        if n < 2 or not r["p2p_GBps"]:
            continue
        m = [[float("nan")] * n for _ in range(n)]
        for key, v in r["p2p_GBps"].items():
            i, j = map(int, key.split("->"))
            m[i][j] = v
        fig, ax = plt.subplots(figsize=(4.5, 4))
        im = ax.imshow(m); fig.colorbar(im, label="GB/s")
        ax.set(xlabel="dst rank", ylabel="src rank", title=f'p2p bandwidth: {r["label"] or k}')
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"p2p_matrix_{r['label'] or k}.png"), dpi=130); plt.close(fig)
    print(f"plots written to {a.out}")


if __name__ == "__main__":
    main()
