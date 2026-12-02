#!/usr/bin/env bash
# UNTESTED (no GPUs when written). Nsight Systems capture of one config. Needs profiling permission on the machine.
# Usage: launchers/profile_nsys.sh TP PP [run_bench.py args...]
# Open the .nsys-rep in Nsight Systems and look at NCCL kernels (ncclDevKernel_AllReduce..., SendRecv) vs compute kernels.
set -euo pipefail
TP=$1; PP=$2; shift 2
cd "$(dirname "$0")/.."
mkdir -p results/nsys
nsys profile -t cuda,nvtx,osrt --force-overwrite=true -o "results/nsys/tp${TP}_pp${PP}" \
  torchrun --standalone --nproc_per_node=$((TP*PP)) bench/run_bench.py --tp "$TP" --pp "$PP" --iters 2 --warmup 1 "$@"
