"""DeepSpeed-Inference comparison (PDF s3 bullet 4).  *** UNTESTED: no GPUs were available when written ***

The model is a Hugging Face causal LM (decision D2: model not yet chosen). Use the SAME model, prompts, batch,
prompt length and generated-token count as the own-implementation runs (PDF p.3). Run the own implementation on
the same model family only if/when HF-weight loading is added (docs/decisions.md D2/D3); until then this gives the
library's number for the agreed model and the comparison is "same workload shape", not "same weights".

  deepspeed --num_gpus 2 bench/compare_deepspeed.py --model <hf-id> --batch 16 --seq 512 --new-tokens 32 --dtype fp16

API names follow the DeepSpeed docs read on 2026-11-03 (init_inference with a tensor_parallel config); the older
mp_size argument is documented as deprecated. Re-check the docs for the pinned DeepSpeed version.
"""
import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from common.envinfo import collect  # noqa: E402
from common.utils import DTYPES, percentile  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument("--kernel-inject", action="store_true", help="replace_with_kernel_inject (off = automatic TP)")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--label", default="")
    p.add_argument("--out", default="results/raw.jsonl")
    # the deepspeed launcher appends these; without them argparse aborts the whole comparison
    p.add_argument("--local_rank", "--local-rank", dest="local_rank", type=int, default=None, help=argparse.SUPPRESS)
    a = p.parse_args()

    import deepspeed
    from transformers import AutoModelForCausalLM

    local, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local)
    dtype = DTYPES[a.dtype]
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).eval()
    engine = deepspeed.init_inference(model, tensor_parallel={"tp_size": world}, dtype=dtype,
                                      replace_with_kernel_inject=a.kernel_inject)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, model.config.vocab_size, (a.batch, a.seq), generator=g).cuda(local)

    def run():
        return engine.module.generate(ids, max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens, do_sample=False)

    for _ in range(a.warmup):
        run()
    torch.cuda.reset_peak_memory_stats()
    lat = []
    for _ in range(a.iters):
        torch.distributed.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run()
        torch.cuda.synchronize()
        lat.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated()
    peaks = [None] * world
    torch.distributed.all_gather_object(peaks, peak)
    if local == 0:
        mean = sum(lat) / len(lat)
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": a.label, "system": "deepspeed",
               "config": {"preset": a.model, "tp": world, "pp": 1, "gpus": world, "micro_batches": 1, "batch": a.batch,
                          "seq": a.seq, "new_tokens": a.new_tokens, "dtype": a.dtype, "mode": "generate"},
               "metrics": {"latency_s_mean": mean, "latency_s_p50": percentile(lat, 50), "latency_s_p95": percentile(lat, 95),
                           "latency_s_all": lat, "tokens_per_s": a.batch * a.new_tokens / mean,
                           "tokens_definition": "generated tokens/s (incl. prefill)",
                           "peak_mem_bytes_per_gpu": peaks, "weight_bytes_per_gpu": [],
                           "comm_fraction_mean": 0.0, "bubble_theoretical": 0.0},
               "env": collect()}
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({"tokens_per_s": rec["metrics"]["tokens_per_s"], "latency_s_mean": mean}))


if __name__ == "__main__":
    main()
