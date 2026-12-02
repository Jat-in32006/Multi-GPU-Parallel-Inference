"""Tensor-parallel transformer block (PDF s3 bullet 2).

Megatron-style layout (background knowledge; verify against the paper before citing):
  attention: q,k,v column-parallel (heads are split across ranks) -> local attention -> o row-parallel (1 all-reduce)
  MLP:       fc1 column-parallel -> GELU (elementwise, local) -> fc2 row-parallel (1 all-reduce)
=> 2 all-reduces per transformer layer. LayerNorms and residuals are replicated on every TP rank.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.parallel_state import ParallelContext
from models.config import GPTConfig
from models.kvcache import KVCache
from models.reference import causal_attention
from tp.layers import ColumnParallelLinear, RowParallelLinear


class TPBlock(nn.Module):
    def __init__(self, cfg: GPTConfig, ctx: ParallelContext, dtype=None):
        super().__init__()
        cfg.check_tp(ctx.tp)
        self.cfg, self.ctx = cfg, ctx
        h = cfg.hidden
        self.heads_local = cfg.n_heads // ctx.tp
        self.ln1 = nn.LayerNorm(h, dtype=dtype, device=ctx.device)
        self.q = ColumnParallelLinear(h, h, ctx, dtype=dtype)
        self.k = ColumnParallelLinear(h, h, ctx, dtype=dtype)
        self.v = ColumnParallelLinear(h, h, ctx, dtype=dtype)
        self.o = RowParallelLinear(h, h, ctx, dtype=dtype)
        self.ln2 = nn.LayerNorm(h, dtype=dtype, device=ctx.device)
        self.fc1 = ColumnParallelLinear(h, cfg.ffn, ctx, dtype=dtype)
        self.fc2 = RowParallelLinear(cfg.ffn, h, ctx, dtype=dtype)

    @torch.no_grad()
    def load_from_reference(self, ref_block):
        for name in ["q", "k", "v", "o", "fc1", "fc2"]:
            src = getattr(ref_block, name)
            getattr(self, name).load_full(src.weight, src.bias)
        for name in ["ln1", "ln2"]:
            getattr(self, name).load_state_dict(getattr(ref_block, name).state_dict())

    def forward(self, x, cache: KVCache = None, li: int = 0):
        B, T, _ = x.shape
        H, D = self.heads_local, self.cfg.head_dim
        y = self.ln1(x)
        q, k, v = (m(y).view(B, T, H, D).transpose(1, 2) for m in (self.q, self.k, self.v))
        past = 0
        if cache is not None:
            past = cache.seq_len
            k, v = cache.update(li, k, v)
        a = causal_attention(q, k, v, past).transpose(1, 2).reshape(B, T, H * D)
        x = x + self.o(a)  # all-reduce #1
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))  # all-reduce #2
