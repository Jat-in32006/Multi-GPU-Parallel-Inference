import torch


class KVCache:
    """Per-stage KV cache. Index i is the stage-LOCAL layer index. Under TP each rank caches only its own heads."""

    def __init__(self, n_local_layers: int):
        self.k = [None] * n_local_layers
        self.v = [None] * n_local_layers
        self.seq_len = 0  # number of tokens already processed by this stage

    def update(self, i: int, k: torch.Tensor, v: torch.Tensor):
        if self.k[i] is None:
            self.k[i], self.v[i] = k, v
        else:
            self.k[i] = torch.cat([self.k[i], k], dim=2)
            self.v[i] = torch.cat([self.v[i], v], dim=2)
        return self.k[i], self.v[i]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v if t is not None)
