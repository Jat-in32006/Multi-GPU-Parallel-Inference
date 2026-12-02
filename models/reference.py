"""Plain single-GPU reference model. NO parallel code on purpose: it is the ground truth that
tensor/pipeline-parallel outputs are compared against (PDF s3, s9, s11)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.config import GPTConfig
from models.kvcache import KVCache


def causal_attention(q, k, v, past: int):
    """q: (B,H,T,D); k,v: (B,H,S,D) with S = past + T. Shared by reference and parallel models."""
    T, S = q.shape[2], k.shape[2]
    if past == 0:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    i = torch.arange(T, device=q.device).unsqueeze(1)
    j = torch.arange(S, device=q.device).unsqueeze(0)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=(j <= past + i))


class RefBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        h = cfg.hidden
        self.cfg = cfg
        self.ln1 = nn.LayerNorm(h)
        self.q, self.k, self.v, self.o = (nn.Linear(h, h) for _ in range(4))
        self.ln2 = nn.LayerNorm(h)
        self.fc1 = nn.Linear(h, cfg.ffn)
        self.fc2 = nn.Linear(cfg.ffn, h)

    def forward(self, x, cache: KVCache = None, li: int = 0):
        B, T, _ = x.shape
        H, D = self.cfg.n_heads, self.cfg.head_dim
        y = self.ln1(x)
        q, k, v = (m(y).view(B, T, H, D).transpose(1, 2) for m in (self.q, self.k, self.v))
        past = 0
        if cache is not None:
            past = cache.seq_len
            k, v = cache.update(li, k, v)
        a = causal_attention(q, k, v, past).transpose(1, 2).reshape(B, T, H * D)
        x = x + self.o(a)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class RefGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.hidden)
        self.pos = nn.Embedding(cfg.max_seq, cfg.hidden)
        self.layers = nn.ModuleList(RefBlock(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.hidden)
        self.lm_head = nn.Linear(cfg.hidden, cfg.vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.normal_(m.bias, std=0.02)

    def new_cache(self) -> KVCache:
        return KVCache(self.cfg.n_layers)

    def forward(self, ids, cache: KVCache = None, last_only: bool = False):
        B, T = ids.shape
        start = cache.seq_len if cache is not None else 0
        x = self.tok(ids) + self.pos(torch.arange(start, start + T, device=ids.device))
        for li, layer in enumerate(self.layers):
            x = layer(x, cache, li)
        if cache is not None:
            cache.seq_len += T
        if last_only:
            x = x[:, -1:, :]
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, ids, n_new: int, use_cache: bool = True):
        """Greedy decoding. Returns (B, n_new) new tokens."""
        out = []
        if use_cache:
            cache = self.new_cache()
            logits = self(ids, cache, last_only=True)
            for _ in range(n_new):
                nxt = logits[:, -1].argmax(-1, keepdim=True)
                out.append(nxt)
                logits = self(nxt, cache, last_only=True)
        else:
            cur = ids
            for _ in range(n_new):
                nxt = self(cur, last_only=True)[:, -1].argmax(-1, keepdim=True)
                out.append(nxt)
                cur = torch.cat([cur, nxt], dim=1)
        return torch.cat(out, dim=1)
