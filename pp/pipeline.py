"""Pipeline-parallel executor with micro-batching (PDF s3 bullet 3), forward-only (inference).

Schedule: GPipe-style fill/drain over micro-batches. Each stage loops over micro-batches in order:
    recv activation from previous stage -> compute (TP all-reduces happen inside) -> async-send to next stage.
Activations are sent between ranks with the SAME tp_rank in adjacent stages (replicated copies; a
scatter/all-gather variant that sends 1/tp of the data is a possible later optimisation).

Bubble measurement: per rank we record `wall` (first op to last op of one pipeline pass) and `busy`
(sum of compute intervals, which include the stage's TP collectives). idle = wall - busy. NOTE: idle
includes time blocked in p2p recv/send, so it is bubble + stage imbalance + p2p cost, not a pure bubble.
Compare with pp.partition.theoretical_bubble_fraction.
"""
from typing import List, Optional

import torch

from common import comm
from common.parallel_state import ParallelContext
from common.utils import now
from pp.partition import micro_batch_sizes


class PipelineRunner:
    def __init__(self, stage, ctx: ParallelContext, scatter: bool = False):
        """scatter=True (optimisation, off by default): send only this rank's 1/tp slice of the activation to the next
        stage and rebuild the full activation there with an all-gather inside the TP group. Cuts p2p bytes by tp at the
        cost of one extra all-gather per micro-batch; worth it when the p2p link is slower than the TP links."""
        self.stage, self.ctx = stage, ctx
        self.scatter = scatter and ctx.tp > 1
        self.act_dtype = next(stage.parameters()).dtype
        self.last_timing = None

    def new_caches(self, n_micro: int):
        return [self.stage.new_cache() for _ in range(n_micro)]

    @torch.no_grad()
    def forward(self, ids: Optional[torch.Tensor], batch: int, seq: int, n_micro: int,
                caches: Optional[list] = None, last_only: bool = False,
                measure: bool = False) -> Optional[List[torch.Tensor]]:
        """ids: (batch, seq) on the first stage, None elsewhere. Returns per-micro-batch logits on the last stage."""
        ctx, st = self.ctx, self.stage
        sizes = micro_batch_sizes(batch, n_micro)
        chunks = list(torch.split(ids, sizes, dim=0)) if st.is_first else None
        outs, pending = [], []
        busy = 0.0
        # (start, end) of each micro-batch's compute on this rank as ABSOLUTE time.perf_counter() values: on one machine this
        # clock is shared by all processes, so stages can be aligned exactly afterwards (the project is single-machine, PDF p.10)
        intervals = []
        t_start = now(ctx.device) if measure else 0.0
        for i, mb in enumerate(sizes):
            if st.is_first:
                x = chunks[i]
            else:
                if self.scatter:
                    piece = torch.empty(mb, seq, st.cfg.hidden // ctx.tp, dtype=self.act_dtype, device=ctx.device)
                    comm.recv(piece, ctx.global_rank(ctx.pp_rank - 1))
                    x = comm.all_gather_last_dim(piece, ctx.tp_group, ctx.tp)
                else:
                    x = torch.empty(mb, seq, st.cfg.hidden, dtype=self.act_dtype, device=ctx.device)
                    comm.recv(x, ctx.global_rank(ctx.pp_rank - 1))
            if measure:
                t0 = now(ctx.device)
            y = st(x, caches[i] if caches is not None else None, last_only=last_only)
            if measure:
                t1 = now(ctx.device)
                busy += t1 - t0
                intervals.append((t0, t1))
            if st.is_last:
                outs.append(y)
            else:
                if self.scatter:
                    y = y.chunk(ctx.tp, dim=-1)[ctx.tp_rank]
                pending.append(comm.send_async(y, ctx.global_rank(ctx.pp_rank + 1)))
        for handle, _keepalive in pending:
            handle.wait()
        if measure:
            wall = now(ctx.device) - t_start
            self.last_timing = {"wall": wall, "busy": busy, "idle_frac": 1.0 - busy / wall if wall > 0 else 0.0,
                                "pp_rank": ctx.pp_rank, "tp_rank": ctx.tp_rank, "n_micro": n_micro, "intervals": intervals, "t_start": t_start}
        return outs if st.is_last else None

    @torch.no_grad()
    def generate(self, ids: Optional[torch.Tensor], batch: int, seq: int, n_new: int, n_micro: int,
                 measure: bool = False):
        """Greedy decoding with per-micro-batch KV caches held by each stage. Returns (batch, n_new) tokens on ALL ranks.
        Every step runs a full pipeline pass (fill + drain), which is how naive pipelined decoding behaves."""
        ctx = self.ctx
        caches = self.new_caches(n_micro)
        cur, cur_len = ids, seq
        toks, timings = [], []
        last_global = ctx.global_rank(ctx.pp - 1, 0)
        for _ in range(n_new):
            logits = self.forward(cur, batch, cur_len, n_micro, caches, last_only=True, measure=measure)
            if measure:
                timings.append(self.last_timing)
            nxt = torch.empty(batch, 1, dtype=torch.long, device=ctx.device)
            if ctx.is_last_stage:
                nxt = torch.cat([l[:, -1].argmax(-1) for l in logits], dim=0).unsqueeze(1)
            if ctx.pp > 1:
                comm.broadcast(nxt, last_global)
            toks.append(nxt)
            cur, cur_len = nxt, 1
        self.step_timings = timings
        return torch.cat(toks, dim=1)
