"""Run a grid of configurations (PDF s5 experiments) by launching bench/run_bench.py under torchrun.

Example (4 GPUs):
  python bench/sweep.py --gpus 4 --preset large --tp 1 2 4 --pp 1 2 4 --micro 1 2 4 8 \
      --batch 16 --seq 512 --new-tokens 32 --dtype fp16 --out results/sweep_large.jsonl
Interconnect study (NVLink vs PCIe): rerun the same grid with --gpu-ids pinned to GPU sets that have
the topology you want (see `nvidia-smi topo -m`) and different --label values.
"""
import argparse
import itertools
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=int, required=True, help="max GPUs to use")
    p.add_argument("--arch", default="gpt", choices=["gpt", "llama"])
    p.add_argument("--preset", default=None)
    p.add_argument("--model-path", default=None, help="HF dir/id (llama arch, real weights)")
    p.add_argument("--scatter", default="off", choices=["off", "on", "both"], help="pp activation scatter/gather optimisation")
    p.add_argument("--tp", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--pp", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--micro", type=int, nargs="+", default=[1, 4])
    p.add_argument("--batch", type=int, nargs="+", default=[16])
    p.add_argument("--seq", type=int, nargs="+", default=[512])
    p.add_argument("--new-tokens", type=int, nargs="+", default=[0])
    p.add_argument("--dtype", default="fp16")
    p.add_argument("--gpu-ids", default=None, help="CUDA_VISIBLE_DEVICES for the runs, e.g. 0,1")
    p.add_argument("--backend", default=None)
    p.add_argument("--label", default="")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--out", default="results/sweep.jsonl")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    if a.preset is None:
        a.preset = "llama-tiny" if a.arch == "llama" else "large"
    scat = {"off": [False], "on": [True], "both": [False, True]}[a.scatter]
    runs = []
    for tp, pp, m, b, s, n, sc in itertools.product(a.tp, a.pp, a.micro, a.batch, a.seq, a.new_tokens, scat):
        if tp * pp > a.gpus:
            continue
        if pp == 1 and m != a.micro[0]:
            continue  # micro-batching only matters when there is a pipeline
        if (pp == 1 or tp == 1) and sc:
            continue  # scatter/gather needs both TP and PP
        if m > b:
            continue
        runs.append((tp, pp, m, b, s, n, sc))
    print(f"{len(runs)} runs")
    env = dict(os.environ)
    if a.gpu_ids:
        env["CUDA_VISIBLE_DEVICES"] = a.gpu_ids
    for tp, pp, m, b, s, n, sc in runs:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={tp * pp}",
               str(ROOT / "bench" / "run_bench.py"), "--preset", a.preset, "--tp", str(tp), "--pp", str(pp),
               "--micro-batches", str(m), "--batch", str(b), "--seq", str(s), "--new-tokens", str(n),
               "--dtype", a.dtype, "--iters", str(a.iters), "--label", a.label, "--out", a.out, "--arch", a.arch]
        if a.model_path:
            cmd += ["--model-path", a.model_path]
        if sc:
            cmd += ["--pp-scatter"]
        if a.backend:
            cmd += ["--backend", a.backend]
        print(" ".join(cmd))
        if not a.dry_run:
            r = subprocess.run(cmd, env=env)
            if r.returncode:
                print(f"!! run failed (rc={r.returncode}); continuing", file=sys.stderr)


if __name__ == "__main__":
    main()
