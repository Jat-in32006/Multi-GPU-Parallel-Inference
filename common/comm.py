"""All collectives / p2p go through here so communication time and call counts can be measured.

Timing mode synchronises the device around every call (CUDA) so the measured time is the time the
rank is blocked on communication. It perturbs overlap, so run it as a SEPARATE pass from the headline
throughput timing (bench/run_bench.py does this).
"""
import time
from collections import defaultdict
from typing import List

import torch
import torch.distributed as dist


class CommStats:
    def __init__(self):
        self.enabled = False
        self.reset()

    def reset(self):
        self.calls = defaultdict(int)
        self.seconds = defaultdict(float)
        self.bytes = defaultdict(int)

    def total_seconds(self) -> float:
        return sum(self.seconds.values())

    def as_dict(self):
        return {k: {"calls": self.calls[k], "seconds": self.seconds[k], "bytes": self.bytes[k]}
                for k in self.calls}


STATS = CommStats()


def _sync(t: torch.Tensor):
    if t.is_cuda:
        torch.cuda.synchronize(t.device)


class _Timer:
    def __init__(self, name, t):
        self.name, self.t = name, t

    def __enter__(self):
        if STATS.enabled:
            _sync(self.t)
            self.t0 = time.perf_counter()

    def __exit__(self, *a):
        if STATS.enabled:
            _sync(self.t)
            STATS.calls[self.name] += 1
            STATS.seconds[self.name] += time.perf_counter() - self.t0
            STATS.bytes[self.name] += self.t.numel() * self.t.element_size()


def all_reduce(t: torch.Tensor, group) -> torch.Tensor:
    with _Timer("all_reduce", t):
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=group)
    return t


def all_gather_last_dim(t: torch.Tensor, group, world: int) -> torch.Tensor:
    t = t.contiguous()
    out: List[torch.Tensor] = [torch.empty_like(t) for _ in range(world)]
    with _Timer("all_gather", t):
        dist.all_gather(out, t, group=group)
    return torch.cat(out, dim=-1)


def send_async(t: torch.Tensor, dst_global: int):
    t = t.contiguous()
    return dist.isend(t, dst=dst_global), t


def recv(t: torch.Tensor, src_global: int):
    with _Timer("recv", t):
        dist.recv(t, src=src_global)
    return t


def broadcast(t: torch.Tensor, src_global: int):
    with _Timer("broadcast", t):
        dist.broadcast(t, src=src_global)
    return t
