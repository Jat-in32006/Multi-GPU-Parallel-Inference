"""Lazy, shard-aware loading of Hugging Face safetensors checkpoints (needed for 'same model' comparisons, PDF s3 bullet 4).

Each rank reads ONLY the slice of each tensor it owns (safetensors slicing), so a 7B model is never fully materialised
per rank. Local directories are tested. Hub download (resolve_path with a hub id) needs network + huggingface_hub and
is NOT tested here; check the model's licence first (PDF p.2).
"""
import json
import os
from typing import Dict, Optional

import torch


def resolve_path(model: str) -> str:
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download  # network; untested in the sandbox
    return snapshot_download(model, allow_patterns=["*.safetensors", "*.json", "tokenizer*"])


class LazyCheckpoint:
    def __init__(self, path: str):
        from safetensors import safe_open
        self._open = safe_open
        self.path = path
        idx = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx) as f:
                self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        else:
            single = os.path.join(path, "model.safetensors")
            if not os.path.exists(single):
                raise FileNotFoundError(f"no model.safetensors(.index.json) in {path}")
            with safe_open(single, framework="pt") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles = {}

    def _h(self, fname):
        if fname not in self._handles:
            self._handles[fname] = self._open(os.path.join(self.path, fname), framework="pt")
        return self._handles[fname]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def shape(self, name: str):
        return tuple(self._h(self.weight_map[name]).get_slice(name).get_shape())

    def get(self, name: str, dim: Optional[int] = None, start: int = 0, end: Optional[int] = None) -> torch.Tensor:
        """Whole tensor, or the [start:end) slice along `dim` (0 or 1)."""
        sl = self._h(self.weight_map[name]).get_slice(name)
        if dim is None:
            return sl[:]
        shp = sl.get_shape()
        end = shp[dim] if end is None else end
        if dim == 0:
            return sl[start:end]
        if dim == 1:
            return sl[:, start:end]
        raise ValueError("dim must be 0 or 1")

    def get_shard(self, name: str, dim: int, rank: int, world: int) -> torch.Tensor:
        n = self.shape(name)[dim]
        if n % world:
            raise ValueError(f"{name}: dim {dim} size {n} not divisible by {world}")
        c = n // world
        return self.get(name, dim, rank * c, (rank + 1) * c)
