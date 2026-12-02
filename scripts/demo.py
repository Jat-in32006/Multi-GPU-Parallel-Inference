"""Live demo (CPU, no GPU needed): tensor x pipeline parallel inference reproduces the single-GPU model exactly.

  python scripts/demo.py            # TP=2 x PP=2 = 4 processes on the tiny model

Shows (the PDF's definition-of-done items that can be shown without GPUs): output equivalence, greedy generation with KV
cache, number of all-reduces per layer, pipeline bubble measured vs theoretical. It does NOT show speed: CPU numbers are
not performance results."""
import os
import pathlib
import socket
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from common import comm  # noqa: E402
from common.parallel_state import cleanup, init_parallel  # noqa: E402
from models.config import get_config  # noqa: E402
from models.parallel_gpt import ParallelGPTStage  # noqa: E402
from models.reference import RefGPT  # noqa: E402
from pp.partition import theoretical_bubble_fraction  # noqa: E402
from pp.pipeline import PipelineRunner  # noqa: E402


def worker(rank, world, port, tp, pp, m):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    ctx = init_parallel(tp=tp, pp=pp, backend="gloo")
    cfg = get_config("tiny")
    torch.manual_seed(1)
    ref = RefGPT(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (4, 8))
    stage = ParallelGPTStage(cfg, ctx).eval()
    stage.load_from_reference(ref)
    runner = PipelineRunner(stage, ctx)
    comm.STATS.reset(); comm.STATS.enabled = True
    outs = runner.forward(ids if ctx.is_first_stage else None, 4, 8, m, measure=True)
    comm.STATS.enabled = False
    info = {"rank": ctx.rank, "pp_rank": ctx.pp_rank, "tp_rank": ctx.tp_rank, "layers": stage.layer_ids,
            "all_reduces": comm.STATS.calls["all_reduce"], "idle": runner.last_timing["idle_frac"]}
    if ctx.is_last_stage and ctx.tp_rank == 0:
        with torch.no_grad():
            want = ref(ids)
        info["max_abs_err"] = (torch.cat(outs, 0) - want).abs().max().item()
    toks = runner.generate(ids if ctx.is_first_stage else None, 4, 8, 6, m)
    if ctx.rank == 0:
        info["generated_equal"] = bool(torch.equal(toks, ref.generate(ids, 6)))
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, info)
    if ctx.rank == 0:
        print(f"\nTP={tp} x PP={pp}, {m} micro-batches, model: tiny GPT ({cfg.n_params():,} params)")
        for g in gathered:
            print(f"  rank {g['rank']}: stage {g['pp_rank']} tp-shard {g['tp_rank']} layers {g['layers']} "
                  f"all-reduces {g['all_reduces']} idle {g['idle']:.2f}" + (f"  max|err| vs single-GPU = {g['max_abs_err']:.2e}" if "max_abs_err" in g else ""))
        print(f"  greedy generation with KV cache identical to single-GPU: {gathered[0]['generated_equal']}")
        print(f"  theoretical bubble (p-1)/(m+p-1) = {theoretical_bubble_fraction(pp, m):.2f} (measured idle also includes p2p + imbalance)")
    cleanup()


if __name__ == "__main__":
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    mp.spawn(worker, args=(4, port, 2, 2, 2), nprocs=4, join=True)
