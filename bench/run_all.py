"""Run the whole experiment programme of the PDF (s5, s8 weeks 1,7,8,9) on the GPU machine, then analyse.

  python bench/run_all.py --gpus 4 --arch llama --model-path <hf-dir-or-id> --dtype fp16 --out results/full
  python bench/run_all.py --gpus 4 --arch gpt --preset large --dry-run          # just print the commands

Stages (use --skip to omit): env, tests, baseline, sweep, comm, libs, analyze.
  env      record versions + `nvidia-smi topo -m`
  tests    pytest (CPU/gloo) and the GPU/NCCL tests
  baseline single-GPU baseline (HF for llama, plain PyTorch for gpt): prefill + generation
  sweep    TP 1/2/4 x PP 1/2/4 x micro-batches, batch and sequence sweeps, scatter on/off
  comm     interconnect microbenchmark, plus one run per --gpu-sets entry (e.g. "0,1;0,2" for NVLink vs PCIe pairs)
  libs     DeepSpeed-Inference and vLLM TP (need --model-path; versions unpinned -> record them)
  analyze  tables, plots, draft report
UNTESTED on GPUs: written against the CPU path and the library docs. Expect to fix small things on first contact.
"""
import argparse
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = sys.executable


def sh(cmd, dry, env=None):
    print("+", " ".join(str(c) for c in cmd))
    if dry:
        return 0
    try:
        r = subprocess.run([str(c) for c in cmd], env=env, cwd=ROOT)
    except FileNotFoundError as e:
        print(f"!! command not found ({e.filename}), continuing", file=sys.stderr)
        return 127
    if r.returncode:
        print(f"!! failed (rc={r.returncode}), continuing", file=sys.stderr)
    return r.returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", type=int, required=True)
    p.add_argument("--arch", default="llama", choices=["gpt", "llama"])
    p.add_argument("--preset", default=None)
    p.add_argument("--model-path", default=None)
    p.add_argument("--dtype", default="fp16")
    p.add_argument("--batch", type=int, nargs="+", default=[16])
    p.add_argument("--seq", type=int, nargs="+", default=[512])
    p.add_argument("--batch-sweep", type=int, nargs="*", default=[1, 4, 16, 64])
    p.add_argument("--seq-sweep", type=int, nargs="*", default=[128, 512, 2048])
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--micro", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--gpu-sets", default="", help='semicolon-separated CUDA_VISIBLE_DEVICES sets, e.g. "0,1;0,2"')
    p.add_argument("--label", default="programme", help="one label for every record of this run, so baselines and sweeps of the same workload group together")
    p.add_argument("--backend", default=None, help="gloo = CPU dress rehearsal of the whole programme (use a tiny preset); default NCCL on GPUs")
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--out", default="results/full")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    out = pathlib.Path(a.out)
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    model = ["--arch", a.arch] + (["--model-path", a.model_path] if a.model_path else
                                  (["--preset", a.preset] if a.preset else []))
    tps = [t for t in (1, 2, 4, 8) if t <= a.gpus]
    pps = tps
    raw, comm_f = out / "raw.jsonl", out / "comm.jsonl"
    be = ["--backend", a.backend] if a.backend else []
    comm_small = ["--max-mb", "4", "--p2p-mb", "4", "--iters", "5", "--warmup", "2"] if a.backend == "gloo" else []
    stage = lambda s: s not in a.skip  # noqa: E731

    if stage("env"):
        sh([PY, "scripts/record_env.py"], a.dry_run)
        sh(["nvidia-smi", "topo", "-m"], a.dry_run)
    if stage("tests"):
        sh([PY, "-m", "pytest", "tests", "-q", "-x"], a.dry_run)
    if stage("baseline"):
        impl = "hf" if a.arch == "llama" else "reference"
        # one single-GPU baseline per workload the sweeps will run, so scaling efficiency exists for every point (PDF: "if the model fits")
        loads = [(a.batch[0], a.seq[0], n) for n in (0, a.new_tokens)]
        loads += [(b, a.seq[0], 0) for b in a.batch_sweep] + [(a.batch[0], s_, 0) for s_ in a.seq_sweep]
        for b, s_, n in dict.fromkeys(loads):
            sh([PY, "bench/run_bench.py", *model, "--impl", impl, "--batch", b, "--seq", s_, "--new-tokens", n,
                "--dtype", a.dtype, "--label", a.label, "--out", raw, *be], a.dry_run)
    if stage("sweep"):
        base = [PY, "bench/sweep.py", "--gpus", a.gpus, *model, "--dtype", a.dtype, "--out", raw, *be]
        # (1) TP degree x PP stages x micro-batch count (covers TP only, PP only, TP x PP); prefill and generation
        for n in (0, a.new_tokens):
            sh([*base, "--tp", *tps, "--pp", *pps, "--micro", *a.micro, "--batch", a.batch[0], "--seq", a.seq[0],
                "--new-tokens", n, "--scatter", "both", "--label", a.label], a.dry_run)
        # (2) batch size and sequence length sweeps at the best-guess configs
        for tp, pp in [(t, q) for t in tps for q in pps if 1 < t * q <= a.gpus]:
            for b in a.batch_sweep:  # micro-batch count cannot exceed the batch size
                sh([*base, "--tp", tp, "--pp", pp, "--micro", min(max(a.micro), b), "--batch", b, "--seq", a.seq[0],
                    "--new-tokens", 0, "--label", a.label], a.dry_run)
            sh([*base, "--tp", tp, "--pp", pp, "--micro", max(a.micro), "--batch", a.batch[0], "--seq", *a.seq_sweep,
                "--new-tokens", 0, "--label", a.label], a.dry_run)
    if stage("comm"):
        sh([PY, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={a.gpus}", "bench/comm_microbench.py",
            "--label", f"all{a.gpus}", "--out", comm_f, *be, *comm_small], a.dry_run)
        for gs in [g for g in a.gpu_sets.split(";") if g]:
            n = len(gs.split(","))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gs)
            sh([PY, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}", "bench/comm_microbench.py",
                "--label", f"gpus{gs.replace(',', '+')}", "--out", comm_f, *be, *comm_small], a.dry_run, env)
    if stage("libs"):
        if not a.model_path:
            print("skip libs: pass --model-path (a HF model both libraries can load)")
        else:
            for t in tps:
                sh(["deepspeed", "--num_gpus", t, "bench/compare_deepspeed.py", "--model", a.model_path, "--batch", a.batch[0],
                    "--seq", a.seq[0], "--new-tokens", a.new_tokens, "--dtype", a.dtype, "--out", raw], a.dry_run)
                sh([PY, "bench/compare_vllm.py", "--model", a.model_path, "--tp", t, "--batch", a.batch[0], "--seq", a.seq[0],
                    "--new-tokens", a.new_tokens, "--dtype", {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}[a.dtype],
                    "--out", raw], a.dry_run)
    if stage("analyze"):
        sh([PY, "bench/analyze.py", raw, "--out", out / "plots"], a.dry_run)
        # the comm stage can be skipped (e.g. the premise tier); analysing a file that was never
        # produced used to kill the whole run at the last step
        if comm_f.exists() or stage("comm"):
            sh([PY, "bench/analyze_comm.py", comm_f, "--out", out / "plots"], a.dry_run)
        sh([PY, "bench/make_report.py", "--raw", raw, "--comm", comm_f, "--plots", out / "plots", "--out", out / "report_draft.md"], a.dry_run)


if __name__ == "__main__":
    main()
