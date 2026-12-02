"""The memory planner's weight arithmetic must equal the real stage modules' parameter bytes (exact), not merely look plausible."""
import itertools

import pytest
import torch

from bench.plan import GIB, get_cfg, kv_params_per_token, options, plan, weight_params
from common.parallel_state import ParallelContext
from models.kvcache import KVCache
from models.llama_parallel import LlamaParallelStage
from models.parallel_gpt import ParallelGPTStage
from pp.partition import partition_layers


def fake_ctx(tp, pp, pp_rank, tp_rank=0):
    """Module constructors only read shapes from the context, so no process group is needed to build a stage."""
    return ParallelContext(pp_rank * tp + tp_rank, tp * pp, tp, pp, tp_rank, pp_rank, None, None, torch.device("meta"), "none")


@pytest.mark.parametrize("arch,preset", [("gpt", "tiny"), ("llama", "llama-tiny")])
@pytest.mark.parametrize("tp,pp", [(1, 1), (2, 1), (1, 2), (2, 2), (1, 4), (2, 4)])
def test_planned_weights_equal_actual_stage_parameters(arch, preset, tp, pp):
    cfg = get_cfg(arch, preset)
    if cfg.n_heads % tp or (arch == "llama" and cfg.n_kv_heads % tp) or cfg.vocab_size % tp and arch == "gpt":
        pytest.skip("tp does not divide this tiny model")
    split = partition_layers(cfg.n_layers, pp)
    for s in range(pp):
        ctx = fake_ctx(tp, pp, s)
        stage = (ParallelGPTStage if arch == "gpt" else LlamaParallelStage)(cfg, ctx, dtype=torch.float32)
        actual = sum(p.numel() for p in stage.parameters())
        assert weight_params(arch, cfg, tp, split[s], s == 0, s == pp - 1) == actual, f"{arch} tp{tp} pp{pp} stage {s}"


def test_kv_formula_matches_a_real_cache():
    cfg = get_cfg("llama", "llama-tiny")
    tp, layers, tokens = 2, 3, 20
    cache = KVCache(layers)
    for i in range(layers):  # what LlamaTPBlock stores: (batch=1, kv_heads/tp, tokens, head_dim) for k and v
        k = torch.zeros(1, cfg.n_kv_heads // tp, tokens, cfg.head_dim)
        cache.update(i, k, k.clone())
    assert cache.nbytes() == kv_params_per_token("llama", cfg, tp, layers) * tokens * 4


def test_eight_billion_shape_does_not_fit_one_16gb_gpu_but_fits_split_across_two():
    cfg = get_cfg("llama", "llama-8b")
    one = plan("llama", cfg, 1, 1, 4, 128, 8, "fp16", 16)
    assert one["fits"] is False and one["max_gpu_total_gib"] > 14.5  # ~8B params x 2 bytes
    for tp, pp in [(2, 1), (1, 2)]:
        assert plan("llama", cfg, tp, pp, 4, 128, 8, "fp16", 16)["fits"] is True, (tp, pp)


def test_options_rank_valid_configs_and_flag_invalid_ones():
    cfg = get_cfg("llama", "llama-8b")
    opts = options("llama", cfg, 4, 4, 128, 8, "fp16", 24)
    valid = [o for o in opts if o["valid"]]
    assert [o["max_gpu_total_gib"] for o in valid] == sorted(o["max_gpu_total_gib"] for o in valid)
    assert plan("llama", cfg, 3, 1, 4, 128, 8, "fp16", 24)["valid"] is False  # 8 KV heads not divisible by 3
    assert plan("llama", cfg, 1, 64, 4, 128, 8, "fp16", 24)["valid"] is False  # more stages than layers
    assert plan("llama", cfg, 1, 1, 4, 128, 8, "fp16", None)["fits"] is None   # no GPU size given: no verdict


def test_headroom_is_an_explicit_assumption_that_changes_the_verdict():
    cfg = get_cfg("llama", "llama-1b")
    tight = plan("llama", cfg, 1, 1, 8, 256, 16, "fp16", 3.0, headroom=0.0)
    safe = plan("llama", cfg, 1, 1, 8, 256, 16, "fp16", 3.0, headroom=0.3)
    assert tight["fits"] is True and safe["fits"] is False and tight["max_gpu_total_gib"] == safe["max_gpu_total_gib"]
