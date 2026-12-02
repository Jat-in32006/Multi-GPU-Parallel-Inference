"""vLLM tensor-parallel comparison (PDF s3 bullet 4).  *** UNTESTED: no GPUs were available when written ***

  python bench/compare_vllm.py --model <hf-id> --tp 2 --batch 16 --seq 512 --new-tokens 32 --dtype fp16

Uses LLM(tensor_parallel_size=...). The PDF names only vLLM TP; --pp is exposed because vLLM documents pipeline
parallelism too, but whether to include it is open decision D3. The call pattern (LLM(...tensor_parallel_size...), TokensPrompt,
SamplingParams(max_tokens, temperature, ignore_eos), llm.generate) was checked against vLLM's published offline-inference
example (not executed: vLLM needs a CUDA GPU). vLLM changes quickly (PDF p.3): re-check the docs for the pinned version. NOTE: vLLM runs its own scheduler/CUDA graphs, so this is a library
reference point, not an identical-algorithm comparison; say so in the report.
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
from common.utils import percentile  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--dtype", default="float16", help="vLLM dtype string: float16 / bfloat16 / float32")
    p.add_argument("--gpu-mem-util", type=float, default=0.9)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--label", default="")
    p.add_argument("--out", default="results/raw.jsonl")
    a = p.parse_args()

    from vllm import LLM, SamplingParams
    try:  # documented in vLLM's offline-inference examples; a plain dict with the same key is the older equivalent
        from vllm.inputs import TokensPrompt
    except ImportError:  # pragma: no cover
        TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}  # noqa: E731

    llm = LLM(model=a.model, tensor_parallel_size=a.tp, pipeline_parallel_size=a.pp, dtype=a.dtype,
              max_model_len=a.seq + a.new_tokens, gpu_memory_utilization=a.gpu_mem_util)
    from transformers import AutoConfig
    vocab = AutoConfig.from_pretrained(a.model).vocab_size
    g = torch.Generator().manual_seed(0)
    prompts = [TokensPrompt(prompt_token_ids=row.tolist()) for row in torch.randint(0, vocab, (a.batch, a.seq), generator=g)]
    # ignore_eos + max_tokens generates exactly new_tokens tokens (as in vLLM's own long-context example)
    sp = SamplingParams(temperature=0.0, max_tokens=a.new_tokens, ignore_eos=True)

    for _ in range(a.warmup):
        llm.generate(prompts, sp, use_tqdm=False)
    lat = []
    for _ in range(a.iters):
        t0 = time.perf_counter()
        llm.generate(prompts, sp, use_tqdm=False)
        lat.append(time.perf_counter() - t0)
    mean = sum(lat) / len(lat)
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "label": a.label, "system": "vllm",
           "config": {"preset": a.model, "tp": a.tp, "pp": a.pp, "gpus": a.tp * a.pp, "micro_batches": 1, "batch": a.batch,
                      "seq": a.seq, "new_tokens": a.new_tokens, "dtype": a.dtype, "mode": "generate"},
           "metrics": {"latency_s_mean": mean, "latency_s_p50": percentile(lat, 50), "latency_s_p95": percentile(lat, 95),
                       "latency_s_all": lat, "tokens_per_s": a.batch * a.new_tokens / mean,
                       "tokens_definition": "generated tokens/s (incl. prefill)",
                       "peak_mem_bytes_per_gpu": [], "weight_bytes_per_gpu": [],
                       "comm_fraction_mean": 0.0, "bubble_theoretical": 0.0},
           "env": collect()}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({"tokens_per_s": rec["metrics"]["tokens_per_s"], "latency_s_mean": mean}))


if __name__ == "__main__":
    main()
