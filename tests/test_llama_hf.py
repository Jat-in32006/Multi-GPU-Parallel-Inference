"""Our TP/PP Llama-family stage must reproduce Hugging Face's logits and greedy tokens (CPU, fp32, gloo).
Models are built locally with random weights (no downloads), saved as safetensors, and loaded through LazyCheckpoint."""
import pytest
import torch

from tests import workers_llama
from tests.helpers import launch

transformers = pytest.importorskip("transformers")


def build(kind, tie=False, shard=False, tmp_path=None):
    torch.manual_seed(3)
    common = dict(hidden_size=64, intermediate_size=176, num_hidden_layers=4, num_attention_heads=8,
                  num_key_value_heads=4, vocab_size=130, max_position_embeddings=128, tie_word_embeddings=tie)
    if kind == "llama":
        cfg = transformers.LlamaConfig(rms_norm_eps=1e-5, **common)
        model = transformers.LlamaForCausalLM(cfg)
    else:
        cfg = transformers.Qwen2Config(rms_norm_eps=1e-5, **common)
        model = transformers.Qwen2ForCausalLM(cfg)
    model = model.eval()
    with torch.no_grad():  # make activations O(1) so wrong RoPE/GQA/bias handling cannot hide below the tolerance
        for n, p in model.named_parameters():
            if "norm" in n:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.normal_(0, 0.15)
        if tie:
            model.tie_weights()
    path = str(tmp_path)
    model.save_pretrained(path, max_shard_size="40KB" if shard else "5GB")
    ids = torch.randint(0, cfg.vocab_size, (4, 6))
    with torch.no_grad():
        want = model(ids).logits.float()
        cur, toks = ids, []
        for _ in range(4):  # greedy by full recompute (no cache, no eos handling quirks)
            nxt = model(cur).logits[:, -1].argmax(-1, keepdim=True)
            toks.append(nxt)
            cur = torch.cat([cur, nxt], 1)
    return path, ids, want, torch.cat(toks, 1)


# (kind, tie, shard, tp, pp, n_micro)
CASES = [
    ("llama", False, False, 1, 1, 1),
    ("llama", False, False, 2, 1, 1),
    ("llama", False, True, 4, 1, 1),   # tp=4: vocab 130 is padded to 132; sharded multi-file checkpoint
    ("llama", False, False, 1, 2, 2),
    ("llama", False, False, 2, 2, 2),  # TP x PP
    ("qwen2", False, False, 2, 1, 1),  # q/k/v bias path
    ("qwen2", False, False, 2, 2, 2),
    ("llama", True, False, 2, 2, 1),   # tied embeddings with embedding and head on different stages
]


@pytest.mark.parametrize("kind,tie,shard,tp,pp,m", CASES)
def test_matches_huggingface(kind, tie, shard, tp, pp, m, tmp_path):
    path, ids, want, toks = build(kind, tie, shard, tmp_path)
    launch(workers_llama.hf_worker, tp * pp, tp, pp, m, path, ids, want, toks)


def test_unsupported_rope_scaling_raises():
    from models.llama_parallel import from_hf_config
    cfg = transformers.LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=1, num_attention_heads=4,
                                   rope_parameters={"rope_type": "linear", "factor": 2.0, "rope_theta": 10000.0})
    with pytest.raises(NotImplementedError):
        from_hf_config(cfg)
