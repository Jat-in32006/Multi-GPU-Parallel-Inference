"""Model configuration. The real model is UNDECIDED (docs/decisions.md D2), so the project ships a
from-scratch GPT-style decoder with size presets. Replace/extend once the client names a model."""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 128
    hidden: int = 64
    n_layers: int = 4
    n_heads: int = 4
    ffn: int = 256
    max_seq: int = 64

    @property
    def head_dim(self) -> int:
        return self.hidden // self.n_heads

    def check_tp(self, tp: int):
        for name, v in [("n_heads", self.n_heads), ("ffn", self.ffn), ("hidden", self.hidden),
                        ("vocab_size", self.vocab_size)]:
            if v % tp:
                raise ValueError(f"{name}={v} is not divisible by tp={tp}")

    def n_params(self) -> int:
        h, f, v = self.hidden, self.ffn, self.vocab_size
        per_layer = 4 * (h * h + h) + (h * f + f) + (f * h + h) + 4 * h  # qkvo + mlp + 2 LayerNorm
        return per_layer * self.n_layers + v * h + self.max_seq * h + 2 * h + v * h  # emb, pos, ln_f, lm_head

    def to_dict(self):
        return asdict(self)


PRESETS = {
    # tiny: unit tests on CPU
    "tiny": GPTConfig(128, 64, 4, 4, 256, 64),
    # ~0.1B: quick GPU smoke runs
    "small": GPTConfig(32000, 768, 12, 12, 3072, 1024),
    # ~1.3B: fits one 16GB GPU in fp16, useful for a measurable single-GPU baseline
    "large": GPTConfig(32000, 2048, 24, 16, 8192, 2048),
    # ~6.7B: ~13GB of fp16 weights; the first size where splitting across GPUs matters on 16GB cards
    "xl": GPTConfig(32000, 4096, 32, 32, 16384, 2048),
}


def get_config(name: str) -> GPTConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name}; choose from {list(PRESETS)}")
    return PRESETS[name]
