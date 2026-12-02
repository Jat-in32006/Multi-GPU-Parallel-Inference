# Runbook: from zero to results on the GPU machine

1. Environment: `python -m venv .venv && source .venv/bin/activate`; install the CUDA build of PyTorch from pytorch.org;
   `pip install -r requirements.txt`. DeepSpeed/vLLM: `pip install -r requirements-gpu.txt` (if they conflict on torch, use a second venv
   and run the library comparisons from it).
1b. No GPU machine yet? `notebooks/gpu_run_2gpu.ipynb` runs the 2-GPU subset on Kaggle's free dual-T4 (see `docs/get_gpus.md`).
2. Fast path (everything): 
   `python bench/run_all.py --gpus 4 --arch llama --model-path <hf-dir-or-id> --dtype fp16 --gpu-sets "0,1;0,2" --out results/full`
   (`--dry-run` prints the commands; `--skip tests libs` to omit stages). Output: raw JSONL, plots, `report_draft.md`.
3. Or step by step:
   - Week 1: `launchers/week1_baseline.sh` (topology, env record, single-GPU baseline).
   - Correctness: `pytest tests -q` (CPU) then `launchers/run_gpu_tests.sh` (NCCL; fp32/fp16/bf16). Agree tolerances first (D7).
   - Sweeps: `python bench/sweep.py --gpus 4 --arch llama --model-path ... --tp 1 2 4 --pp 1 2 4 --micro 1 2 4 8 --batch 16 --seq 512 --new-tokens 32 --dtype fp16 --scatter both --out results/sweep.jsonl`
   - Interconnect: `torchrun --standalone --nproc_per_node=4 bench/comm_microbench.py --label all4 --out results/comm.jsonl`; for NVLink-vs-PCIe pairs
     use `CUDA_VISIBLE_DEVICES=<ids>` (see `nvidia-smi topo -m`) and different `--label`.
   - Libraries: `deepspeed --num_gpus N bench/compare_deepspeed.py --model <hf> ...`, `python bench/compare_vllm.py --model <hf> --tp N ...`
     (same batch/seq/new-tokens/dtype as ours).
   - Profile: `--torch-profiler results/trace` or `launchers/profile_nsys.sh` (needs profiling permission).
   - Analyse: `python bench/analyze.py results/*.jsonl --out results/plots`, `python bench/analyze_comm.py results/comm*.jsonl`, `python bench/make_report.py ...`.
4. Model notes: real weights work for Llama/Qwen2-style checkpoints (safetensors) with default RoPE; tp must divide n_heads, n_kv_heads and ffn.
   Check each model's licence (PDF p.2). Scaled-RoPE models (e.g. Llama-3.1 long context) raise NotImplementedError by design.
Rules (PDF p.3, s11): warm-up, fixed seeds, same workload everywhere, record versions/topology, report real numbers, keep raw logs.
Expect first-contact fixes on the GPU path (NCCL, DeepSpeed/vLLM APIs): those parts were never executed when written.
