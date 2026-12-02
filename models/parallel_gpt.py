"""One pipeline stage of the GPT model, with tensor-parallel layers inside (TP x PP building block).

Stage 0 owns the embeddings; the last stage owns ln_f + lm_head (column-parallel, gathered).
Embeddings are REPLICATED across TP ranks (simple; a vocab-parallel embedding is a later optimisation
and a design decision, see docs/decisions.md).
"""
from typing import Optional, Sequence

import torch
import torch.nn as nn

from common.parallel_state import ParallelContext
from models.config import GPTConfig
from models.kvcache import KVCache
from models.reference import RefGPT
from pp.partition import partition_layers
from tp.blocks import TPBlock
from tp.layers import ColumnParallelLinear


class ParallelGPTStage(nn.Module):
    def __init__(self, cfg: GPTConfig, ctx: ParallelContext, split: Optional[Sequence[int]] = None,
                 dtype=None):
        super().__init__()
        cfg.check_tp(ctx.tp)
        self.cfg, self.ctx = cfg, ctx
        self.split = list(split) if split is not None else partition_layers(cfg.n_layers, ctx.pp)
        start = sum(self.split[:ctx.pp_rank])
        self.layer_ids = list(range(start, start + self.split[ctx.pp_rank]))
        self.is_first, self.is_last = ctx.is_first_stage, ctx.is_last_stage
        dev, h = ctx.device, cfg.hidden
        if self.is_first:
            self.tok = nn.Embedding(cfg.vocab_size, h, dtype=dtype, device=dev)
            self.pos = nn.Embedding(cfg.max_seq, h, dtype=dtype, device=dev)
        self.layers = nn.ModuleList(TPBlock(cfg, ctx, dtype=dtype) for _ in self.layer_ids)
        if self.is_last:
            self.ln_f = nn.LayerNorm(h, dtype=dtype, device=dev)
            self.lm_head = ColumnParallelLinear(h, cfg.vocab_size, ctx, bias=False, gather_output=True, dtype=dtype)

    def new_cache(self) -> KVCache:
        return KVCache(len(self.layers))

    @torch.no_grad()
    def init_random(self, seed: int = 1234, std: float = 0.02):
        """Shard-local random init for benchmarking (no full weights ever materialised). NOT for equivalence tests."""
        g = torch.Generator(device="cpu").manual_seed(seed + 1000 * self.ctx.rank)
        for p in self.parameters():
            if p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32).mul_(std).to(p.dtype))

    @torch.no_grad()
    def load_from_reference(self, ref: RefGPT):
        if self.is_first:
            self.tok.load_state_dict(ref.tok.state_dict())
            self.pos.load_state_dict(ref.pos.state_dict())
        for local, gid in enumerate(self.layer_ids):
            self.layers[local].load_from_reference(ref.layers[gid])
        if self.is_last:
            self.ln_f.load_state_dict(ref.ln_f.state_dict())
            self.lm_head.load_full(ref.lm_head.weight)

    def forward(self, x, cache: KVCache = None, last_only: bool = False):
        """First stage: x = token ids (B,T). Other stages: x = activations (B,T,hidden)."""
        if self.is_first:
            B, T = x.shape
            start = cache.seq_len if cache is not None else 0
            x = self.tok(x) + self.pos(torch.arange(start, start + T, device=x.device))
        for li, layer in enumerate(self.layers):
            x = layer(x, cache, li)
        if cache is not None:
            cache.seq_len += x.shape[1]
        if self.is_last:
            if last_only:
                x = x[:, -1:, :]
            return self.lm_head(self.ln_f(x))
        return x

    def weight_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())
