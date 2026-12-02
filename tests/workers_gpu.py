"""NCCL/GPU equivalence workers. UNTESTED here (no GPUs when written). Tolerances are PLACEHOLDERS for decision D7."""
import os

import torch

from common.parallel_state import cleanup, init_parallel
from models.config import get_config
from models.parallel_gpt import ParallelGPTStage
from models.reference import RefGPT
from pp.pipeline import PipelineRunner

TOL = {"fp32": 1e-3, "fp16": 2e-2, "bf16": 5e-2}  # max abs logit error vs fp32 CPU reference (tiny model)
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def gpu_worker(rank, world, port, tp, pp, n_micro, dtype, scatter):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    ctx = init_parallel(tp=tp, pp=pp)  # NCCL
    assert ctx.backend == "nccl" and ctx.device.type == "cuda"
    cfg = get_config("tiny")
    torch.manual_seed(42)
    ref = RefGPT(cfg).eval()  # fp32, CPU: ground truth
    ids = torch.randint(0, cfg.vocab_size, (4, 8))
    with torch.no_grad():
        want = ref(ids)
    stage = ParallelGPTStage(cfg, ctx, dtype=DT[dtype]).eval()
    stage.load_from_reference(ref)
    runner = PipelineRunner(stage, ctx, scatter=scatter)
    outs = runner.forward(ids.to(ctx.device) if ctx.is_first_stage else None, 4, 8, n_micro)
    if ctx.is_last_stage:
        got = torch.cat(outs, 0).float().cpu()
        err = (got - want).abs().max().item()
        assert err < TOL[dtype], f"{dtype}: max abs error {err} >= {TOL[dtype]}"
    if dtype == "fp32":  # greedy tokens must be identical in fp32
        want_t = ref.generate(ids, 4)
        got_t = runner.generate(ids.to(ctx.device) if ctx.is_first_stage else None, 4, 8, 4, n_micro).cpu()
        assert torch.equal(got_t, want_t), f"tokens differ\n{got_t}\n{want_t}"
    cleanup()
