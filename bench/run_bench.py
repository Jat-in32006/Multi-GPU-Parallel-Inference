"""Benchmark one configuration. Launch with torchrun, nproc_per_node = tp*pp:

  torchrun --standalone --nproc_per_node=4 bench/run_bench.py --arch llama --model-path <hf-dir-or-id> --tp 2 --pp 2 \
      --micro-batches 4 --batch 16 --seq 512 --new-tokens 32 --dtype fp16 --out results/raw.jsonl

Models:  --arch gpt   (from-scratch GPT presets: tiny/small/large/xl, random weights)
         --arch llama (Llama/Qwen2-style; --preset llama-1b|llama-3b|llama-8b shapes with random weights, or
                       --model-path <HF dir or hub id> for real weights, loaded shard-by-shard)
Systems: --impl parallel   our TP x PP implementation
         --impl reference  single-GPU plain PyTorch GPT (arch gpt only)
         --impl hf         single-GPU Hugging Face model (arch llama): the baseline for the SAME weights
Modes:   --new-tokens 0 = prefill only (one forward pass); >0 = greedy generation with KV cache.
Passes (separate so instrumentation does not distort the headline numbers):
  1 timed pass -> latency p50/p95, tokens/s, peak memory per GPU
  2 TTFT pass  -> latency of generating 1 token (time to first token); TPOT = (latency - TTFT)/(new_tokens-1)
  3 comm pass  -> fraction of time blocked in collectives / p2p (device-synchronised timing)
  4 bubble pass (pp>1) -> per-stage idle fraction vs theoretical (p-1)/(m+p-1)
Every record carries config + environment (PDF p.3, s11).
"""
import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from common import comm  # noqa: E402
from common.envinfo import collect  # noqa: E402
from common.parallel_state import cleanup, init_parallel  # noqa: E402
from common.utils import DTYPES, now, percentile, set_seed  # noqa: E402
from models.config import PRESETS as GPT_PRESETS  # noqa: E402
from models.llama_parallel import LLAMA_PRESETS  # noqa: E402
from pp.partition import theoretical_bubble_fraction  # noqa: E402
from pp.pipeline import PipelineRunner  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["gpt", "llama"], default="gpt")
    p.add_argument("--preset", default=None)
    p.add_argument("--model-path", default=None, help="HF dir or hub id (arch llama): real weights")
    p.add_argument("--impl", choices=["parallel", "reference", "hf"], default="parallel")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--split", type=str, default=None, help="comma-separated layers per stage, e.g. 7,5")
    p.add_argument("--pp-scatter", action="store_true", help="send 1/tp activation slices between stages")
    p.add_argument("--micro-batches", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=32)
    p.add_argument("--new-tokens", type=int, default=0)
    p.add_argument("--dtype", choices=list(DTYPES), default="fp32")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--instr-iters", type=int, default=2)
    p.add_argument("--backend", default=None, help="force gloo for CPU dry runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--label", default="")
    p.add_argument("--torch-profiler", default=None, help="dir to write a chrome trace per rank")
    p.add_argument("--out", default="results/raw.jsonl")
    a = p.parse_args()
    if a.model_path:
        a.arch = "llama"
    if a.preset is None:
        a.preset = "llama-tiny" if a.arch == "llama" else "tiny"
    return a


def build_hf_single(a, cfg, dev, dtype):
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM
    if a.model_path:
        from models.hf_loader import resolve_path
        return AutoModelForCausalLM.from_pretrained(resolve_path(a.model_path), torch_dtype=dtype).to(dev).eval()
    hc = LlamaConfig(vocab_size=cfg.vocab_size, hidden_size=cfg.hidden, intermediate_size=cfg.ffn,
                     num_hidden_layers=cfg.n_layers, num_attention_heads=cfg.n_heads, num_key_value_heads=cfg.n_kv_heads,
                     head_dim=cfg.head_dim, max_position_embeddings=cfg.max_seq, rms_norm_eps=cfg.norm_eps,
                     tie_word_embeddings=cfg.tie_embeddings)
    set_seed(a.seed)
    # build directly on the target device in the target dtype: a too-big model then fails with a clean CUDA OOM
    # (the evidence that it does not fit one GPU) instead of exhausting host RAM with an fp32 copy
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(dev):
            m = LlamaForCausalLM(hc)
    finally:
        torch.set_default_dtype(old_dtype)
    return m.eval()


def main():
    a = parse()
    dtype = DTYPES[a.dtype]
    ckpt = None
    if a.arch == "llama":
        from models.llama_parallel import LlamaParallelStage, from_hf_config
        if a.model_path:
            from transformers import AutoConfig
            from models.hf_loader import LazyCheckpoint, resolve_path
            path = resolve_path(a.model_path)
            cfg = from_hf_config(AutoConfig.from_pretrained(path))
            ckpt = LazyCheckpoint(path)
        else:
            cfg = LLAMA_PRESETS[a.preset]
        Stage = LlamaParallelStage
    else:
        from models.parallel_gpt import ParallelGPTStage as Stage
        from models.reference import RefGPT
        cfg = GPT_PRESETS[a.preset]
    max_seq = cfg.max_seq
    if a.seq + a.new_tokens > max_seq:
        raise SystemExit(f"seq+new_tokens={a.seq + a.new_tokens} exceeds max_seq={max_seq}")
    if a.impl != "parallel" and a.tp * a.pp != 1:
        raise SystemExit("single-GPU baselines (--impl reference/hf) need --tp 1 --pp 1")
    if a.impl == "reference" and a.arch != "gpt":
        raise SystemExit("--impl reference is for --arch gpt; use --impl hf for llama")
    if a.impl == "hf" and a.arch != "llama":
        raise SystemExit("--impl hf needs --arch llama")

    ctx = None
    if a.impl == "parallel":
        ctx = init_parallel(a.tp, a.pp, a.backend)
        dev, world, rank = ctx.device, ctx.world_size, ctx.rank
        split = [int(x) for x in a.split.split(",")] if a.split else None
        model = Stage(cfg, ctx, split=split, dtype=dtype).eval()
        if ckpt is not None:
            model.load_from_checkpoint(ckpt)
        else:
            model.init_random(a.seed)
        weight_bytes = model.weight_bytes()
        runner = PipelineRunner(model, ctx, scatter=a.pp_scatter)
    else:
        dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if torch.cuda.is_available() and a.backend != "gloo" else torch.device("cpu")
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        world, rank = 1, 0
        if a.impl == "reference":
            set_seed(a.seed)
            model = RefGPT(cfg).to(device=dev, dtype=dtype).eval()
        else:
            model = build_hf_single(a, cfg, dev, dtype)
        weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    g = torch.Generator().manual_seed(a.seed)
    ids = torch.randint(0, cfg.vocab_size, (a.batch, a.seq), generator=g).to(dev)
    first = ctx is None or ctx.is_first_stage

    @torch.no_grad()
    def run_once(measure=False, n_new=None):
        n = a.new_tokens if n_new is None else n_new
        if a.impl == "reference":
            return model.generate(ids, n) if n else model(ids, last_only=True)
        if a.impl == "hf":
            if n:
                return model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, min_new_tokens=n,
                                      do_sample=False, pad_token_id=0)
            return model(ids, use_cache=False, logits_to_keep=1).logits
        if n:
            return runner.generate(ids if first else None, a.batch, a.seq, n, a.micro_batches, measure=measure)
        return runner.forward(ids if first else None, a.batch, a.seq, a.micro_batches, last_only=True, measure=measure)

    def barrier():
        if world > 1:
            dist.barrier()

    for _ in range(a.warmup):
        run_once()
    barrier()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # 1) timed pass
    lat = []
    for _ in range(a.iters):
        barrier()
        t0 = now(dev)
        run_once()
        barrier()
        lat.append(now(dev) - t0)
    peak = torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else None
    mean_lat = sum(lat) / len(lat)

    # 2) time-to-first-token pass (generation mode only)
    ttft = tpot = None
    if a.new_tokens > 1:
        tl = []
        for _ in range(max(a.instr_iters, 2)):
            barrier()
            t0 = now(dev)
            run_once(n_new=1)
            barrier()
            tl.append(now(dev) - t0)
        ttft = sum(tl) / len(tl)
        tpot = max(mean_lat - ttft, 0.0) / (a.new_tokens - 1)

    # 3) communication-timing pass
    comm_frac, comm_detail = 0.0, {}
    if world > 1:
        comm.STATS.reset()
        comm.STATS.enabled = True
        t_total = 0.0
        for _ in range(a.instr_iters):
            barrier()
            t0 = now(dev)
            run_once()
            t_total += now(dev) - t0
        comm.STATS.enabled = False
        comm_frac = comm.STATS.total_seconds() / t_total if t_total else 0.0
        comm_detail = comm.STATS.as_dict()

    # 4) bubble pass (also records the per-micro-batch compute intervals used for the pipeline timeline)
    bubble = None
    if ctx is not None and ctx.pp > 1:
        idle, last = [], None
        for _ in range(a.instr_iters):
            barrier()
            run_once(measure=True)
            last = runner.step_timings[0] if a.new_tokens else runner.last_timing  # generation: the prefill pass
            if a.new_tokens:
                idle.append(sum(t["idle_frac"] for t in runner.step_timings) / len(runner.step_timings))
            else:
                idle.append(last["idle_frac"])
        bubble = {"pp_rank": ctx.pp_rank, "tp_rank": ctx.tp_rank, "idle_frac": sum(idle) / len(idle),
                  "wall": last["wall"], "t_start": last["t_start"], "intervals": last["intervals"]}

    if a.torch_profiler:
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev.type == "cuda" else [])
        os.makedirs(a.torch_profiler, exist_ok=True)
        barrier()
        with profile(activities=acts) as prof:
            run_once()
        prof.export_chrome_trace(os.path.join(a.torch_profiler, f"trace_rank{rank}.json"))

    mine = {"rank": rank, "pp_rank": ctx.pp_rank if ctx else None, "tp_rank": ctx.tp_rank if ctx else None,
            "layers": len(model.layer_ids) if ctx else None, "weight_bytes": weight_bytes, "peak_bytes": peak,
            "comm_frac": comm_frac, "bubble": bubble}
    allr = [None] * world
    if world > 1:
        dist.all_gather_object(allr, mine)
    else:
        allr = [mine]

    if rank == 0:
        # PDF s2: "metrics collected per stage" -> one entry per rank, plus the measured pipeline timeline (tp_rank 0 of each stage)
        per_rank = [{"rank": r["rank"], "pp_rank": r["pp_rank"], "tp_rank": r["tp_rank"], "layers": r["layers"],
                     "weight_bytes": r["weight_bytes"], "peak_bytes": r["peak_bytes"], "comm_frac": r["comm_frac"],
                     "idle_frac": r["bubble"]["idle_frac"] if r["bubble"] else None} for r in allr]
        timeline = None
        if bubble:
            # align all stages on the shared monotonic clock: time 0 = earliest pass start, wall = last pass end
            bs = [r["bubble"] for r in allr if r["bubble"]]
            base = min(b["t_start"] for b in bs)
            timeline = {"n_stages": a.pp, "n_micro": a.micro_batches, "step": "prefill pass" if a.new_tokens else "forward pass",
                        "wall_s": max(b["t_start"] + b["wall"] for b in bs) - base,
                        "intervals": [{"stage": b["pp_rank"], "mb": i, "start": st - base, "end": en - base}
                                      for b in bs if b["tp_rank"] == 0 for i, (st, en) in enumerate(b["intervals"])]}
        n_gen = a.new_tokens
        system = {"parallel": "own-parallel", "reference": "own-reference", "hf": "hf-single"}[a.impl]
        rec = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": a.label, "system": system,
            "config": {"arch": a.arch, "preset": a.model_path or a.preset, "params": cfg.n_params(), "tp": a.tp, "pp": a.pp,
                       "gpus": a.tp * a.pp, "micro_batches": a.micro_batches, "batch": a.batch, "seq": a.seq,
                       "new_tokens": n_gen, "dtype": a.dtype, "split": a.split, "pp_scatter": a.pp_scatter,
                       "backend": getattr(ctx, "backend", "none"), "mode": "generate" if n_gen else "prefill"},
            "metrics": {
                "latency_s_mean": mean_lat, "latency_s_p50": percentile(lat, 50), "latency_s_p95": percentile(lat, 95),
                "latency_s_all": lat, "ttft_s": ttft, "tpot_s": tpot,
                "tokens_per_s": (a.batch * n_gen if n_gen else a.batch * a.seq) / mean_lat,
                "tokens_definition": "generated tokens/s (incl. prefill)" if n_gen else "prompt tokens/s (single forward)",
                "weight_bytes_per_gpu": [r["weight_bytes"] for r in allr],
                "peak_mem_bytes_per_gpu": [r["peak_bytes"] for r in allr],
                "comm_fraction_mean": sum(r["comm_frac"] for r in allr) / len(allr),
                "comm_fraction_max": max(r["comm_frac"] for r in allr),
                "comm_detail_rank0": comm_detail,
                "per_rank": per_rank, "pipeline_timeline": timeline,
                "bubble_measured_idle_frac": (sum(r["bubble"]["idle_frac"] for r in allr) / len(allr)) if bubble else None,
                "bubble_theoretical": theoretical_bubble_fraction(a.pp, a.micro_batches) if a.pp > 1 else 0.0,
            },
            "env": collect(),
        }
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: rec["metrics"][k] for k in ["latency_s_mean", "ttft_s", "tpot_s", "tokens_per_s",
                                                       "comm_fraction_mean", "bubble_measured_idle_frac"]}))
    if ctx is not None:
        cleanup()


if __name__ == "__main__":
    main()
