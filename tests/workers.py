"""Worker functions run in spawned processes (CPU, gloo). Equivalence is checked against the plain RefGPT."""
import os

import torch
import torch.distributed as dist

from common import comm
from common.parallel_state import init_parallel, cleanup
from models.config import get_config
from models.parallel_gpt import ParallelGPTStage
from models.reference import RefGPT
from pp.pipeline import PipelineRunner
from tp.layers import ColumnParallelLinear, RowParallelLinear

ATOL = 1e-4  # fp32, CPU. Documented tolerance for tests only; real-GPU tolerance is decision D7.


def _setup(rank, world, port, tp, pp):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    return init_parallel(tp=tp, pp=pp, backend="gloo")


def linear_worker(rank, world, port, tp):
    ctx = _setup(rank, world, port, tp, 1)
    torch.manual_seed(0)
    inf, hid, outf = 16, 32, 8
    x = torch.randn(5, 3, inf)
    w1, b1 = torch.randn(hid, inf), torch.randn(hid)
    w2, b2 = torch.randn(outf, hid), torch.randn(outf)
    full1 = x @ w1.T + b1
    # column-parallel alone: local slice equals the matching slice of the full output
    col = ColumnParallelLinear(inf, hid, ctx)
    col.load_full(w1, b1)
    y = col(x)
    s = slice(rank * (hid // tp), (rank + 1) * (hid // tp))
    assert torch.allclose(y, full1[..., s], atol=1e-5)
    # column-parallel with gather equals the full output
    colg = ColumnParallelLinear(inf, hid, ctx, gather_output=True)
    colg.load_full(w1, b1)
    assert torch.allclose(colg(x), full1, atol=1e-5)
    # column -> row composition (the MLP pattern) equals the dense two-layer product
    row = RowParallelLinear(hid, outf, ctx)
    row.load_full(w2, b2)
    ref = full1 @ w2.T + b2
    assert torch.allclose(row(col(x)), ref, atol=1e-4), (row(col(x)) - ref).abs().max()
    cleanup()


def model_worker(rank, world, port, tp, pp, n_micro, batch, seq, split, scatter=False):
    ctx = _setup(rank, world, port, tp, pp)
    cfg = get_config("tiny")
    torch.manual_seed(42)
    ref = RefGPT(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (batch, seq))
    with torch.no_grad():
        want = ref(ids)
    stage = ParallelGPTStage(cfg, ctx, split=split).eval()
    stage.load_from_reference(ref)
    runner = PipelineRunner(stage, ctx, scatter=scatter)
    comm.STATS.reset()
    comm.STATS.enabled = True
    outs = runner.forward(ids if ctx.is_first_stage else None, batch, seq, n_micro)
    comm.STATS.enabled = False
    if ctx.is_last_stage:
        got = torch.cat(outs, dim=0)
        err = (got - want).abs().max().item()
        assert err < ATOL, f"max abs error {err}"
    if tp > 1:  # all-reduce count: 2 per layer owned by this stage (attention out-proj + MLP down-proj)
        n_ar = comm.STATS.calls["all_reduce"]
        want_ar = 2 * len(stage.layer_ids) * n_micro
        assert n_ar == want_ar, (n_ar, want_ar)
    if scatter and pp > 1 and not ctx.is_first_stage:  # one extra all-gather per micro-batch rebuilds the activation
        assert comm.STATS.calls["all_gather"] >= n_micro
    cleanup()


def generate_worker(rank, world, port, tp, pp, n_micro, batch, seq, n_new):
    ctx = _setup(rank, world, port, tp, pp)
    cfg = get_config("tiny")
    torch.manual_seed(7)
    ref = RefGPT(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (batch, seq))
    want = ref.generate(ids, n_new, use_cache=True)
    want_nocache = ref.generate(ids, n_new, use_cache=False)
    assert torch.equal(want, want_nocache), "reference: KV-cache decoding differs from full recompute"
    stage = ParallelGPTStage(cfg, ctx).eval()
    stage.load_from_reference(ref)
    runner = PipelineRunner(stage, ctx)
    got = runner.generate(ids if ctx.is_first_stage else None, batch, seq, n_new, n_micro)
    assert torch.equal(got, want), f"generated tokens differ\n{got}\n{want}"
    cleanup()
