"""Column-parallel and row-parallel linear layers from scratch (PDF s3 bullet 1).

Y = X W^T + b with W of shape (out, in), as in torch.nn.Linear.
  ColumnParallelLinear: split W along OUT  -> each rank computes a slice of Y; no communication
                        (optionally all-gather to rebuild the full Y).
  RowParallelLinear:    split W along IN and take the matching slice of X -> each rank computes a
                        partial sum; ALL-REDUCE(sum) gives Y. Bias is added once, after the reduce.
Inference only: no autograd-aware collectives are implemented.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import comm
from common.parallel_state import ParallelContext


class ColumnParallelLinear(nn.Module):
    def __init__(self, in_f, out_f, ctx: ParallelContext, bias=True, gather_output=False,
                 dtype=None, device=None):
        super().__init__()
        if out_f % ctx.tp:
            raise ValueError(f"out_features {out_f} not divisible by tp {ctx.tp}")
        self.ctx, self.gather_output = ctx, gather_output
        self.out_per = out_f // ctx.tp
        dev = device if device is not None else ctx.device
        self.weight = nn.Parameter(torch.empty(self.out_per, in_f, dtype=dtype, device=dev), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(self.out_per, dtype=dtype, device=dev), requires_grad=False) if bias else None

    @torch.no_grad()
    def load_full(self, w, b=None):
        s = slice(self.ctx.tp_rank * self.out_per, (self.ctx.tp_rank + 1) * self.out_per)
        self.weight.copy_(w[s])
        if self.bias is not None:
            self.bias.copy_(b[s])

    @torch.no_grad()
    def load_shard(self, w, b=None):
        """Copy an ALREADY-sliced shard (rows [rank*out_per, (rank+1)*out_per) of the full weight)."""
        self.weight.copy_(w)
        if self.bias is not None and b is not None:
            self.bias.copy_(b)

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        if self.gather_output and self.ctx.tp > 1:
            y = comm.all_gather_last_dim(y, self.ctx.tp_group, self.ctx.tp)
        return y


class RowParallelLinear(nn.Module):
    """Input is expected ALREADY split along the last dim (the output of a ColumnParallelLinear)."""

    def __init__(self, in_f, out_f, ctx: ParallelContext, bias=True, dtype=None, device=None):
        super().__init__()
        if in_f % ctx.tp:
            raise ValueError(f"in_features {in_f} not divisible by tp {ctx.tp}")
        self.ctx = ctx
        self.in_per = in_f // ctx.tp
        dev = device if device is not None else ctx.device
        self.weight = nn.Parameter(torch.empty(out_f, self.in_per, dtype=dtype, device=dev), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(out_f, dtype=dtype, device=dev), requires_grad=False) if bias else None

    @torch.no_grad()
    def load_full(self, w, b=None):
        s = slice(self.ctx.tp_rank * self.in_per, (self.ctx.tp_rank + 1) * self.in_per)
        self.weight.copy_(w[:, s])
        if self.bias is not None:
            self.bias.copy_(b)

    @torch.no_grad()
    def load_shard(self, w, b=None):
        """Copy an ALREADY-sliced shard (columns [rank*in_per, (rank+1)*in_per) of the full weight)."""
        self.weight.copy_(w)
        if self.bias is not None and b is not None:
            self.bias.copy_(b)

    def forward(self, x):
        y = F.linear(x, self.weight)  # partial sum
        if self.ctx.tp > 1:
            y = comm.all_reduce(y, self.ctx.tp_group)
        if self.bias is not None:
            y = y + self.bias
        return y
