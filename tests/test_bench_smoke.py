"""The benchmark CLIs run end-to-end (CPU/gloo) and write well-formed records. Numbers are NOT meaningful here."""
import json
import subprocess
import sys

import pytest

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def run(module_args, nproc):
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}", *module_args]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0, r.stderr[-2000:]


def records(p):
    return [json.loads(l) for l in open(p)]


def test_gpt_parallel_and_reference(tmp_path):
    out = tmp_path / "r.jsonl"
    common = ["--preset", "tiny", "--batch", "4", "--seq", "8", "--new-tokens", "3", "--iters", "1", "--warmup", "1",
              "--instr-iters", "1", "--backend", "gloo", "--out", str(out)]
    run(["bench/run_bench.py", "--impl", "reference", *common], 1)
    run(["bench/run_bench.py", "--tp", "1", "--pp", "2", "--micro-batches", "2", *common], 2)
    recs = records(out)
    assert [r["system"] for r in recs] == ["own-reference", "own-parallel"]
    assert "torch" in recs[1]["env"]["packages"] and recs[1]["env"]["python"]  # versions are recorded with every result (PDF s11)
    m = recs[1]["metrics"]
    assert m["tokens_per_s"] > 0 and m["ttft_s"] is not None and m["bubble_measured_idle_frac"] is not None
    assert m["bubble_theoretical"] == pytest.approx(1 / 3)  # (p-1)/(m+p-1) with p=2, m=2


def test_llama_real_checkpoint_hf_baseline_and_parallel(tmp_path):
    transformers = pytest.importorskip("transformers")
    import torch
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(hidden_size=64, intermediate_size=176, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, vocab_size=130, max_position_embeddings=64)
    ck = tmp_path / "ck"
    transformers.LlamaForCausalLM(cfg).save_pretrained(str(ck))
    out = tmp_path / "r.jsonl"
    common = ["--arch", "llama", "--model-path", str(ck), "--batch", "4", "--seq", "8", "--new-tokens", "3", "--iters", "1",
              "--warmup", "1", "--instr-iters", "1", "--backend", "gloo", "--out", str(out)]
    run(["bench/run_bench.py", "--impl", "hf", *common], 1)
    run(["bench/run_bench.py", "--tp", "2", "--pp", "1", *common], 2)
    assert [r["system"] for r in records(out)] == ["hf-single", "own-parallel"]


def test_comm_microbench(tmp_path):
    out = tmp_path / "c.jsonl"
    run(["bench/comm_microbench.py", "--backend", "gloo", "--max-mb", "0.1", "--p2p-mb", "0.1", "--iters", "2",
         "--warmup", "1", "--out", str(out)], 2)
    r = records(out)[0]
    assert r["system"] == "comm-microbench" and r["allreduce"] and set(r["p2p_GBps"]) == {"0->1", "1->0"}


def test_torch_profiler_trace_is_written_per_rank(tmp_path):
    trace = tmp_path / "trace"
    run(["bench/run_bench.py", "--preset", "tiny", "--tp", "1", "--pp", "2", "--micro-batches", "2", "--batch", "4", "--seq", "8",
         "--iters", "1", "--warmup", "1", "--instr-iters", "1", "--backend", "gloo", "--torch-profiler", str(trace),
         "--out", str(tmp_path / "r.jsonl")], 2)
    files = sorted(trace.glob("trace_rank*.json"))
    assert len(files) == 2 and json.loads(files[0].read_text())["traceEvents"]
