"""Equivalence of LlamaParallelStage (loaded from a safetensors checkpoint) vs Hugging Face's own implementation."""
import os

import torch

from common.parallel_state import cleanup, init_parallel
from models.hf_loader import LazyCheckpoint
from models.llama_parallel import LlamaParallelStage, from_hf_config
from pp.pipeline import PipelineRunner


def hf_worker(rank, world, port, tp, pp, n_micro, path, ids, want_logits, want_tokens):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    ctx = init_parallel(tp=tp, pp=pp, backend="gloo")
    from transformers import AutoConfig
    cfg = from_hf_config(AutoConfig.from_pretrained(path))
    stage = LlamaParallelStage(cfg, ctx).eval()
    stage.load_from_checkpoint(LazyCheckpoint(path))
    runner = PipelineRunner(stage, ctx)
    B, T = ids.shape
    outs = runner.forward(ids if ctx.is_first_stage else None, B, T, n_micro)
    if ctx.is_last_stage:
        got = torch.cat(outs, dim=0)
        assert got.shape == want_logits.shape, (got.shape, want_logits.shape)
        err = (got - want_logits).abs().max().item()
        assert torch.allclose(got, want_logits, atol=2e-4, rtol=1e-4), f"max abs err {err}"
    n_new = want_tokens.shape[1]
    toks = runner.generate(ids if ctx.is_first_stage else None, B, T, n_new, n_micro)
    assert torch.equal(toks, want_tokens), f"tokens differ\n{toks}\n{want_tokens}"
    cleanup()
