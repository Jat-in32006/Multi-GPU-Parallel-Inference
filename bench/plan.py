"""Memory planner: will this model fit, at which TP x PP, in this much GPU memory?  Pure arithmetic, no GPU needed.

  python bench/plan.py --arch llama --preset llama-8b --tp 2 --pp 1 --batch 16 --seq 512 --new-tokens 32 --dtype fp16 --gpu-mem 16
  python bench/plan.py --arch llama --preset llama-8b --options 4 --gpu-mem 16     # every TP x PP up to 4 GPUs

What is computed EXACTLY (it mirrors our implementation; tests/test_plan.py checks the weight bytes against the real stage modules):
  * weights per GPU: sharded linear layers, replicated norms/embeddings, padded vocab, bias handling, per pipeline stage;
  * KV cache per GPU: 2 x layers on the stage x KV heads per TP rank x head_dim x tokens x batch x bytes.
What is NOT computed: activations, CUDA context, NCCL buffers, allocator fragmentation, library workspaces. They are covered by a
headroom fraction (default 20%, an ASSUMPTION: change it after your first real run shows the true peak). `fits` = (weights + KV) <= (1 - headroom) x GPU memory.
"""
import argparse
import itertools
import json
import pathlib
import sys
from typing import Optional

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from models.config import PRESETS as GPT_PRESETS  # noqa: E402
from models.llama_parallel import LLAMA_PRESETS  # noqa: E402
from pp.partition import partition_layers  # noqa: E402

DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2}
GIB = 1024 ** 3


def get_cfg(arch: str, preset: str):
    table = GPT_PRESETS if arch == "gpt" else LLAMA_PRESETS
    if preset not in table:
        raise KeyError(f"unknown preset '{preset}' for arch {arch}: {list(table)}")
    return table[preset]


def weight_params(arch: str, cfg, tp: int, layers: int, first: bool, last: bool) -> int:
    """Parameters held by ONE GPU of a stage with `layers` layers (matches ParallelGPTStage / LlamaParallelStage exactly)."""
    h = cfg.hidden
    if arch == "gpt":
        f = cfg.ffn
        per_layer = (2 * h                                   # ln1
                     + 3 * (h * h // tp + h // tp)           # q, k, v column-parallel with bias
                     + (h * h // tp + h)                     # o row-parallel (bias replicated)
                     + 2 * h                                 # ln2
                     + (h * f // tp + f // tp)               # fc1
                     + (f * h // tp + h))                    # fc2
        n = per_layer * layers
        if first:
            n += cfg.vocab_size * h + cfg.max_seq * h        # token + position embeddings (replicated)
        if last:
            n += 2 * h + cfg.vocab_size * h // tp            # ln_f + lm_head (column-parallel, no bias)
        return n
    hd, H, KV, f = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads, cfg.ffn
    qkv_bias = (H * hd // tp) + 2 * (KV * hd // tp) if cfg.qkv_bias else 0
    per_layer = (h                                           # input norm
                 + h * H * hd // tp + 2 * (h * KV * hd // tp) + qkv_bias
                 + H * hd * h // tp                          # o_proj (no bias)
                 + h                                         # post-attention norm
                 + 3 * (h * f // tp))                        # gate, up, down
    n = per_layer * layers
    if first:
        n += cfg.vocab_size * h                              # embedding (replicated)
    if last:
        n += h + cfg.padded_vocab(tp) * h // tp              # final norm + lm_head (padded vocab, sharded; stored even if tied)
    return n


def kv_params_per_token(arch: str, cfg, tp: int, layers: int) -> int:
    heads = cfg.n_heads if arch == "gpt" else cfg.n_kv_heads  # GQA caches the un-repeated KV heads
    return 2 * layers * (heads // tp) * cfg.head_dim


def plan(arch: str, cfg, tp: int, pp: int, batch: int, seq: int, new_tokens: int, dtype: str, gpu_mem_gib: Optional[float] = None,
         headroom: float = 0.2, split=None) -> dict:
    b = DTYPE_BYTES[dtype]
    problems = []
    if cfg.n_heads % tp or cfg.ffn % tp or (arch == "llama" and cfg.n_kv_heads % tp) or (arch == "gpt" and cfg.vocab_size % tp):
        problems.append(f"tp={tp} does not divide the head/KV-head/FFN{'/vocab' if arch == 'gpt' else ''} counts of this model")
    if pp > cfg.n_layers:
        problems.append(f"pp={pp} exceeds the {cfg.n_layers} layers")
    if problems:
        return {"valid": False, "problems": problems, "tp": tp, "pp": pp}
    split = list(split) if split else partition_layers(cfg.n_layers, pp)
    tokens = (seq + new_tokens) * batch
    stages = []
    for s, layers in enumerate(split):
        w = weight_params(arch, cfg, tp, layers, s == 0, s == pp - 1) * b
        kv = kv_params_per_token(arch, cfg, tp, layers) * tokens * b
        total = w + kv
        stages.append({"stage": s, "layers": layers, "weights_gib": w / GIB, "kv_gib": kv / GIB, "total_gib": total / GIB,
                       "fits": None if gpu_mem_gib is None else total <= (1 - headroom) * gpu_mem_gib * GIB})
    worst = max(stages, key=lambda x: x["total_gib"])
    return {"valid": True, "problems": [], "arch": arch, "tp": tp, "pp": pp, "gpus": tp * pp, "dtype": dtype, "batch": batch, "seq": seq,
            "new_tokens": new_tokens, "gpu_mem_gib": gpu_mem_gib, "headroom": headroom, "stages": stages,
            "max_gpu_total_gib": worst["total_gib"], "fits": None if gpu_mem_gib is None else all(x["fits"] for x in stages),
            "params_total": cfg.n_params()}


def options(arch: str, cfg, max_gpus: int, batch: int, seq: int, new_tokens: int, dtype: str, gpu_mem_gib: Optional[float], headroom: float = 0.2):
    """Every TP x PP with tp*pp <= max_gpus, smallest memory per GPU first among the valid ones."""
    out = []
    for tp, pp in itertools.product(range(1, max_gpus + 1), repeat=2):
        if tp * pp > max_gpus:
            continue
        p = plan(arch, cfg, tp, pp, batch, seq, new_tokens, dtype, gpu_mem_gib, headroom)
        out.append(p)
    return sorted(out, key=lambda p: (not p["valid"], p.get("max_gpu_total_gib", 1e18), p["tp"] * p["pp"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["gpt", "llama"], default="llama")
    ap.add_argument("--preset", default="llama-8b")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--pp", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--dtype", choices=list(DTYPE_BYTES), default="fp16")
    ap.add_argument("--gpu-mem", type=float, default=None, help="GPU memory in GiB (e.g. 16, 24, 40, 80)")
    ap.add_argument("--headroom", type=float, default=0.2)
    ap.add_argument("--options", type=int, default=0, help="list every TP x PP up to this many GPUs")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cfg = get_cfg(a.arch, a.preset)
    res = (options(a.arch, cfg, a.options, a.batch, a.seq, a.new_tokens, a.dtype, a.gpu_mem, a.headroom) if a.options
           else plan(a.arch, cfg, a.tp, a.pp, a.batch, a.seq, a.new_tokens, a.dtype, a.gpu_mem, a.headroom))
    if a.json:
        print(json.dumps(res, indent=2))
        return
    for p in (res if a.options else [res]):
        if not p["valid"]:
            print(f"TP{p['tp']}xPP{p['pp']}: invalid ({'; '.join(p['problems'])})")
            continue
        verdict = {None: "", True: "  FITS", False: "  DOES NOT FIT"}[p["fits"]]
        print(f"TP{p['tp']}xPP{p['pp']} ({p['gpus']} GPU): max {p['max_gpu_total_gib']:.2f} GiB per GPU{verdict}")
        if not a.options:
            for s in p["stages"]:
                print(f"   stage {s['stage']}: {s['layers']} layers, weights {s['weights_gib']:.2f} GiB + KV {s['kv_gib']:.2f} GiB = {s['total_gib']:.2f} GiB")
    print(f"\n(model ~{cfg.n_params() / 1e9:.2f}B params; excludes activations/CUDA context/NCCL buffers: headroom {a.headroom:.0%} is an assumption)")


if __name__ == "__main__":
    main()
