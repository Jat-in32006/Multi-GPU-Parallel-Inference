"""Interconnect microbenchmark for the NVLink-vs-PCIe analysis (PDF s5 'NVLink vs PCIe', 'Communication share of time').
(Supports the PDF's interconnect analysis; it is a measurement tool, not a project requirement by itself.)

  torchrun --standalone --nproc_per_node=4 bench/comm_microbench.py --label nvlink --out results/comm_nvlink.jsonl
  CUDA_VISIBLE_DEVICES=0,3 torchrun --standalone --nproc_per_node=2 bench/comm_microbench.py --label pcie ...

Measures (all device-synchronised, barrier-aligned):
  * all_reduce latency and bus bandwidth vs message size over all ranks  (busbw = size/t * 2(n-1)/n, NCCL-tests convention)
  * point-to-point GPU->GPU bandwidth for EVERY ordered rank pair at one large size (--p2p-mb) -> shows which pairs are fast
Interpretation guide: tensor parallelism sends activation-sized all-reduces (a few KB-MB) twice per layer, so small-message
LATENCY decides TP viability; pipeline parallelism sends one activation per micro-batch per stage boundary, so p2p bandwidth matters.
"""
import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from common.envinfo import collect  # noqa: E402
from common.parallel_state import cleanup, init_parallel  # noqa: E402
from common.utils import DTYPES, now  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-kb", type=float, default=4)
    p.add_argument("--max-mb", type=float, default=256)
    p.add_argument("--p2p-mb", type=float, default=64)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--dtype", choices=list(DTYPES), default=None)
    p.add_argument("--backend", default=None)
    p.add_argument("--label", default="")
    p.add_argument("--out", default="results/comm.jsonl")
    a = p.parse_args()
    world = int(os.environ.get("WORLD_SIZE", 1))
    ctx = init_parallel(tp=world, pp=1, backend=a.backend)
    dev, rank = ctx.device, ctx.rank
    dtype = DTYPES[a.dtype] if a.dtype else (torch.float16 if dev.type == "cuda" else torch.float32)
    elt = torch.tensor([], dtype=dtype).element_size()

    sizes, s = [], int(a.min_kb * 1024)
    while s <= a.max_mb * 1024 * 1024:
        sizes.append(s)
        s *= 4
    ar = []
    for size in sizes:
        t = torch.ones(size // elt, dtype=dtype, device=dev)
        for _ in range(a.warmup):
            dist.all_reduce(t)
        dist.barrier()
        t0 = now(dev)
        for _ in range(a.iters):
            dist.all_reduce(t)
        lat = (now(dev) - t0) / a.iters
        alg = size / lat / 1e9
        ar.append({"bytes": size, "latency_s": lat, "algbw_GBps": alg, "busbw_GBps": alg * 2 * (world - 1) / world})
        t.fill_(1)  # keep values bounded across sizes
    p2p = {}
    if world >= 2:
        size = int(a.p2p_mb * 1024 * 1024)
        buf = torch.ones(size // elt, dtype=dtype, device=dev)
        for i in range(world):
            for j in range(world):
                if i == j:
                    continue
                dist.barrier()
                if rank in (i, j):
                    for k in range(a.warmup + a.iters):
                        if k == a.warmup:
                            t0 = now(dev)
                        if rank == i:
                            dist.send(buf, dst=j)
                        else:
                            dist.recv(buf, src=i)
                    dt = (now(dev) - t0) / a.iters
                    if rank == j:  # receiver's view
                        p2p[f"{i}->{j}"] = size / dt / 1e9
        gathered = [None] * world
        dist.all_gather_object(gathered, p2p)
        p2p = {k: v for d in gathered for k, v in d.items()}
    if rank == 0:
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "system": "comm-microbench", "label": a.label,
               "world": world, "backend": ctx.backend, "dtype": str(dtype), "allreduce": ar,
               "p2p_GBps": p2p, "p2p_bytes": int(a.p2p_mb * 1024 * 1024), "env": collect()}
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({"allreduce_busbw_GBps": [round(x["busbw_GBps"], 3) for x in ar],
                          "p2p_GBps": {k: round(v, 2) for k, v in p2p.items()}}))
    cleanup()


if __name__ == "__main__":
    main()
