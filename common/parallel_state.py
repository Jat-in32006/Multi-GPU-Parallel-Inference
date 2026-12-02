"""Process-group layout for TP x PP.

Rank layout (PDF s2: pipeline stages on the outside, tensor-parallel shards inside a stage):
    global_rank = pp_rank * tp + tp_rank
TP ranks of one stage are adjacent, so on a typical NVLink box (GPUs 0..3 on one switch/bridge)
the chatty all-reduce group sits on the fastest links. This is an ENGINEERING CHOICE, see docs/decisions.md.
"""
import os
os.environ.setdefault("USE_LIBUV", "0")
from dataclasses import dataclass
from datetime import timedelta
from typing import Optional

import torch
import torch.distributed as dist


@dataclass
class ParallelContext:
    rank: int
    world_size: int
    tp: int
    pp: int
    tp_rank: int
    pp_rank: int
    tp_group: Optional[object]
    pp_group: Optional[object]
    device: torch.device
    backend: str

    @property
    def is_first_stage(self) -> bool:
        return self.pp_rank == 0

    @property
    def is_last_stage(self) -> bool:
        return self.pp_rank == self.pp - 1

    def global_rank(self, pp_rank: int, tp_rank: Optional[int] = None) -> int:
        return pp_rank * self.tp + (self.tp_rank if tp_rank is None else tp_rank)


def single_process_context(device="cpu") -> ParallelContext:
    """tp=pp=1 context without any process group (used by the plain reference/baseline path)."""
    return ParallelContext(0, 1, 1, 1, 0, 0, None, None, torch.device(device), "none")


def init_parallel(tp: int = 1, pp: int = 1, backend: Optional[str] = None,
                  timeout_s: int = 600) -> ParallelContext:
    """Initialise torch.distributed from torchrun-style env vars and build TP / PP groups."""
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", rank))
    if world != tp * pp:
        raise ValueError(f"WORLD_SIZE={world} must equal tp*pp={tp * pp}")
    use_cuda = torch.cuda.is_available() and backend != "gloo"
    backend = backend or ("nccl" if use_cuda else "gloo")
    if use_cuda:
        if torch.cuda.device_count() <= local:
            raise RuntimeError(f"LOCAL_RANK {local} but only {torch.cuda.device_count()} CUDA devices visible")
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, timeout=timedelta(seconds=timeout_s))
    pp_rank, tp_rank = divmod(rank, tp)
    # every rank must create every group, in the same order
    tp_group = pp_group = None
    for s in range(pp):
        g = dist.new_group([s * tp + t for t in range(tp)])
        if s == pp_rank:
            tp_group = g
    for t in range(tp):
        g = dist.new_group([s * tp + t for s in range(pp)])
        if t == tp_rank:
            pp_group = g
    return ParallelContext(rank, world, tp, pp, tp_rank, pp_rank, tp_group, pp_group, device, backend)


def cleanup():
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
