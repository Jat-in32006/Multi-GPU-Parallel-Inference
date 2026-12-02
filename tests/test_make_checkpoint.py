"""A generated random-weight checkpoint must be a genuine Hugging Face checkpoint: HF loads it with no missing/unexpected keys, and our
tensor-parallel loader reproduces HF's logits and greedy tokens from it (tied embeddings included)."""
import dataclasses

import pytest
import torch

from models.llama_parallel import LLAMA_PRESETS
from models.make_checkpoint import make_checkpoint, tensor_specs
from tests import workers_llama
from tests.helpers import launch

transformers = pytest.importorskip("transformers")


def hf_reference(path):
    model = transformers.LlamaForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()
    ids = torch.randint(0, model.config.vocab_size, (4, 6), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = model(ids).logits.float()
        cur, toks = ids, []
        for _ in range(4):
            nxt = model(cur).logits[:, -1].argmax(-1, keepdim=True)
            toks.append(nxt)
            cur = torch.cat([cur, nxt], 1)
    return ids, want, torch.cat(toks, 1)


@pytest.mark.parametrize("tie", [False, True])
def test_checkpoint_is_valid_hf_and_loads_in_our_tp(tmp_path, tie):
    cfg = dataclasses.replace(LLAMA_PRESETS["llama-tiny"], vocab_size=130, n_heads=8, n_kv_heads=4, tie_embeddings=tie)
    info = make_checkpoint(cfg, tmp_path, dtype="fp32", layers_per_shard=1, std=0.15)
    assert info["shards"] >= 3 and info["tensors"] == sum(len(g) for g in tensor_specs(cfg))
    out = transformers.LlamaForCausalLM.from_pretrained(str(tmp_path), output_loading_info=True, torch_dtype=torch.float32)
    model, loading = out
    assert not loading["missing_keys"] and not loading["unexpected_keys"], loading
    assert model.config.tie_word_embeddings == tie
    ids, want, toks = hf_reference(str(tmp_path))
    launch(workers_llama.hf_worker, 4, 2, 2, 2, str(tmp_path), ids, want, toks)  # TP=2 x PP=2 loaded from the generated shards


def test_sharded_checkpoint_streams_and_is_deterministic(tmp_path):
    cfg = LLAMA_PRESETS["llama-tiny"]
    a = make_checkpoint(cfg, tmp_path / "a", "fp16", seed=3, layers_per_shard=2)
    b = make_checkpoint(cfg, tmp_path / "b", "fp16", seed=3, layers_per_shard=2)
    c = make_checkpoint(cfg, tmp_path / "c", "fp16", seed=4, layers_per_shard=2)
    from safetensors import safe_open
    n = a["shards"]
    assert n == 3  # embeddings + layers 1-2 | layers 3-4 | final norm + head
    def first(d):
        with safe_open(str(tmp_path / d / f"model-00001-of-{n:05d}.safetensors"), framework="pt") as f:
            return f.get_tensor("model.embed_tokens.weight")
    assert a["bytes"] == b["bytes"] and torch.equal(first("a"), first("b")) and not torch.equal(first("a"), first("c"))
    assert first("a").dtype == torch.float16
