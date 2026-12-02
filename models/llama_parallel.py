"""Tensor/pipeline-parallel stage for Llama-family decoders (RMSNorm, RoPE, grouped-query attention, SwiGLU).
Covers Llama, and Qwen2-style models (q/k/v bias). Weights come from Hugging Face checkpoints via models.hf_loader.

Supported: default RoPE only (no rope scaling), hidden_act silu, no sliding window, no MoE. Anything else raises
NotImplementedError instead of silently giving wrong outputs. Requires n_heads and n_kv_heads divisible by tp
(KV-head replication for tp > n_kv_heads is NOT implemented). Vocab is padded to a multiple of tp (padding rows are zero
and sliced off the logits).

Same interface as ParallelGPTStage so pp.pipeline.PipelineRunner drives either.
"""
import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import comm
from common.parallel_state import ParallelContext
from models.kvcache import KVCache
from models.reference import causal_attention
from pp.partition import partition_layers
from tp.layers import ColumnParallelLinear, RowParallelLinear


@dataclass(frozen=True)
class LlamaCfg:
    vocab_size: int
    hidden: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ffn: int
    head_dim: int
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qkv_bias: bool = False
    tie_embeddings: bool = False
    max_seq: int = 2048

    def check_tp(self, tp: int):
        if self.n_heads % tp or self.n_kv_heads % tp or self.ffn % tp:
            raise ValueError(f"tp={tp} must divide n_heads={self.n_heads}, n_kv_heads={self.n_kv_heads}, ffn={self.ffn}")

    def padded_vocab(self, tp: int) -> int:
        return math.ceil(self.vocab_size / tp) * tp

    def n_params(self) -> int:
        h, f, hd = self.hidden, self.ffn, self.head_dim
        attn = h * self.n_heads * hd + 2 * h * self.n_kv_heads * hd + self.n_heads * hd * h
        per = attn + 3 * h * f + 2 * h
        head = 0 if self.tie_embeddings else self.vocab_size * h
        return per * self.n_layers + self.vocab_size * h + h + head


def from_hf_config(c) -> LlamaCfg:
    rp = getattr(c, "rope_parameters", None) or {}
    rs = getattr(c, "rope_scaling", None) or {}
    rtype = (rp.get("rope_type") or rs.get("rope_type") or rs.get("type") or "default")
    if rtype != "default":
        raise NotImplementedError(f"rope type '{rtype}' (scaled RoPE) is not implemented")
    theta = rp.get("rope_theta") or getattr(c, "rope_theta", None) or rs.get("rope_theta") or 10000.0
    if getattr(c, "hidden_act", "silu") != "silu":
        raise NotImplementedError(f"hidden_act {c.hidden_act}")
    if getattr(c, "use_sliding_window", False) or getattr(c, "sliding_window", None):
        raise NotImplementedError("sliding-window attention")
    if getattr(c, "mlp_bias", False):
        raise NotImplementedError("mlp_bias")
    mt = getattr(c, "model_type", "llama")
    if mt not in ("llama", "qwen2", "mistral"):
        raise NotImplementedError(f"model_type {mt}: verified only for llama/qwen2-style blocks")
    heads = c.num_attention_heads
    return LlamaCfg(vocab_size=c.vocab_size, hidden=c.hidden_size, n_layers=c.num_hidden_layers, n_heads=heads,
                    n_kv_heads=getattr(c, "num_key_value_heads", None) or heads, ffn=c.intermediate_size,
                    head_dim=getattr(c, "head_dim", None) or c.hidden_size // heads, rope_theta=float(theta),
                    norm_eps=c.rms_norm_eps, qkv_bias=bool(getattr(c, "attention_bias", False)) or mt == "qwen2",
                    tie_embeddings=bool(getattr(c, "tie_word_embeddings", False)),
                    max_seq=getattr(c, "max_position_embeddings", 2048))


# Shape-only presets for benchmarking with random weights (no download). They mirror the public sizes of
# common small models but are NOT those checkpoints.
LLAMA_PRESETS = {
    "llama-tiny": LlamaCfg(130, 64, 4, 4, 2, 176, 16, max_seq=128),
    "llama-1b": LlamaCfg(128256, 2048, 16, 32, 8, 8192, 64, rope_theta=500000.0, norm_eps=1e-5, tie_embeddings=True, max_seq=4096),
    "llama-3b": LlamaCfg(128256, 3072, 28, 24, 8, 8192, 128, rope_theta=500000.0, tie_embeddings=True, max_seq=4096),
    "llama-8b": LlamaCfg(128256, 4096, 32, 32, 8, 14336, 128, rope_theta=500000.0, max_seq=4096),
    # public shapes of the Llama-2 13B and 70B models (random weights here): the sizes where "does not fit one GPU" holds on 24-80 GB cards
    "llama-13b": LlamaCfg(32000, 5120, 40, 40, 40, 13824, 128, rope_theta=10000.0, norm_eps=1e-5, max_seq=4096),
    "llama-34b": LlamaCfg(32000, 8192, 48, 64, 8, 22016, 128, rope_theta=1000000.0, norm_eps=1e-5, max_seq=4096),  # CodeLlama-34B dimensions
    "llama-70b": LlamaCfg(32000, 8192, 80, 64, 8, 28672, 128, rope_theta=10000.0, norm_eps=1e-5, max_seq=4096),
}


class RMSNorm(nn.Module):
    def __init__(self, h, eps, dtype=None, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(h, dtype=dtype, device=device), requires_grad=False)
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(x.dtype)  # same cast order as the HF implementation


def _rotate_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), dim=-1)


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float, dtype):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / head_dim))
    freqs = positions.float()[:, None] * inv[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None]  # (1,1,T,hd)


class LlamaTPBlock(nn.Module):
    def __init__(self, cfg: LlamaCfg, ctx: ParallelContext, dtype=None):
        super().__init__()
        cfg.check_tp(ctx.tp)
        self.cfg, self.ctx = cfg, ctx
        h, hd = cfg.hidden, cfg.head_dim
        self.hl, self.kvl = cfg.n_heads // ctx.tp, cfg.n_kv_heads // ctx.tp
        self.rep = cfg.n_heads // cfg.n_kv_heads
        dev = ctx.device
        self.input_norm = RMSNorm(h, cfg.norm_eps, dtype, dev)
        self.q = ColumnParallelLinear(h, cfg.n_heads * hd, ctx, bias=cfg.qkv_bias, dtype=dtype)
        self.k = ColumnParallelLinear(h, cfg.n_kv_heads * hd, ctx, bias=cfg.qkv_bias, dtype=dtype)
        self.v = ColumnParallelLinear(h, cfg.n_kv_heads * hd, ctx, bias=cfg.qkv_bias, dtype=dtype)
        self.o = RowParallelLinear(cfg.n_heads * hd, h, ctx, bias=False, dtype=dtype)
        self.post_norm = RMSNorm(h, cfg.norm_eps, dtype, dev)
        self.gate = ColumnParallelLinear(h, cfg.ffn, ctx, bias=False, dtype=dtype)
        self.up = ColumnParallelLinear(h, cfg.ffn, ctx, bias=False, dtype=dtype)
        self.down = RowParallelLinear(cfg.ffn, h, ctx, bias=False, dtype=dtype)

    def forward(self, x, cache: KVCache = None, li: int = 0):
        B, T, _ = x.shape
        hd = self.cfg.head_dim
        past = cache.seq_len if cache is not None else 0
        y = self.input_norm(x)
        q = self.q(y).view(B, T, self.hl, hd).transpose(1, 2)
        k = self.k(y).view(B, T, self.kvl, hd).transpose(1, 2)
        v = self.v(y).view(B, T, self.kvl, hd).transpose(1, 2)
        cos, sin = rope_cos_sin(torch.arange(past, past + T, device=x.device), hd, self.cfg.rope_theta, q.dtype)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        if cache is not None:
            k, v = cache.update(li, k, v)  # cache keeps UN-repeated kv heads (GQA saves memory)
        if self.rep > 1:
            k, v = k.repeat_interleave(self.rep, dim=1), v.repeat_interleave(self.rep, dim=1)
        a = causal_attention(q, k, v, past).transpose(1, 2).reshape(B, T, self.hl * hd)
        x = x + self.o(a)  # all-reduce #1
        z = self.post_norm(x)
        return x + self.down(F.silu(self.gate(z)) * self.up(z))  # all-reduce #2


class LlamaParallelStage(nn.Module):
    def __init__(self, cfg: LlamaCfg, ctx: ParallelContext, split: Optional[Sequence[int]] = None, dtype=None):
        super().__init__()
        cfg.check_tp(ctx.tp)
        self.cfg, self.ctx = cfg, ctx
        self.split = list(split) if split is not None else partition_layers(cfg.n_layers, ctx.pp)
        start = sum(self.split[:ctx.pp_rank])
        self.layer_ids = list(range(start, start + self.split[ctx.pp_rank]))
        self.is_first, self.is_last = ctx.is_first_stage, ctx.is_last_stage
        dev, h = ctx.device, cfg.hidden
        if self.is_first:
            self.embed = nn.Embedding(cfg.vocab_size, h, dtype=dtype, device=dev)
        self.layers = nn.ModuleList(LlamaTPBlock(cfg, ctx, dtype) for _ in self.layer_ids)
        if self.is_last:
            self.norm = RMSNorm(h, cfg.norm_eps, dtype, dev)
            self.lm_head = ColumnParallelLinear(h, cfg.padded_vocab(ctx.tp), ctx, bias=False, gather_output=True, dtype=dtype)

    def new_cache(self) -> KVCache:
        return KVCache(len(self.layers))

    @torch.no_grad()
    def init_random(self, seed: int = 1234, std: float = 0.02):
        g = torch.Generator(device="cpu").manual_seed(seed + 1000 * self.ctx.rank)
        for n, p in self.named_parameters():
            if p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32).mul_(std).to(p.dtype))
        if self.is_last:  # zero the vocab padding rows so padded logits are exactly 0 (they are sliced off anyway)
            self._zero_pad_rows()

    @torch.no_grad()
    def _zero_pad_rows(self):
        V, tp, r = self.cfg.vocab_size, self.ctx.tp, self.ctx.tp_rank
        per = self.cfg.padded_vocab(tp) // tp
        lo = max(V - r * per, 0)
        if lo < per:
            self.lm_head.weight[lo:] = 0

    @torch.no_grad()
    def load_from_checkpoint(self, ck):
        """ck: models.hf_loader.LazyCheckpoint. Each rank reads only its own slices."""
        tp, r, cfg = self.ctx.tp, self.ctx.tp_rank, self.cfg
        if self.is_first:
            self.embed.weight.copy_(ck.get("model.embed_tokens.weight"))
        for local, gid in enumerate(self.layer_ids):
            b, P = self.layers[local], f"model.layers.{gid}."
            for mod, name in [(b.q, "self_attn.q_proj"), (b.k, "self_attn.k_proj"), (b.v, "self_attn.v_proj"),
                              (b.gate, "mlp.gate_proj"), (b.up, "mlp.up_proj")]:
                w = ck.get_shard(P + name + ".weight", 0, r, tp)
                bias = ck.get_shard(P + name + ".bias", 0, r, tp) if mod.bias is not None else None
                mod.load_shard(w, bias)
            b.o.load_shard(ck.get_shard(P + "self_attn.o_proj.weight", 1, r, tp))
            b.down.load_shard(ck.get_shard(P + "mlp.down_proj.weight", 1, r, tp))
            b.input_norm.weight.copy_(ck.get(P + "input_layernorm.weight"))
            b.post_norm.weight.copy_(ck.get(P + "post_attention_layernorm.weight"))
        if self.is_last:
            self.norm.weight.copy_(ck.get("model.norm.weight"))
            name = "lm_head.weight" if ck.has("lm_head.weight") else "model.embed_tokens.weight"  # tied embeddings
            per = cfg.padded_vocab(tp) // tp
            lo, hi = r * per, min((r + 1) * per, cfg.vocab_size)
            self.lm_head.weight.zero_()
            if hi > lo:
                self.lm_head.weight[: hi - lo].copy_(ck.get(name, 0, lo, hi))

    def forward(self, x, cache: KVCache = None, last_only: bool = False):
        if self.is_first:
            x = self.embed(x)
        for li, layer in enumerate(self.layers):
            x = layer(x, cache, li)
        if cache is not None:
            cache.seq_len += x.shape[1]
        if self.is_last:
            if last_only:
                x = x[:, -1:, :]
            return self.lm_head(self.norm(x))[..., : self.cfg.vocab_size]
        return x

    def weight_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())
