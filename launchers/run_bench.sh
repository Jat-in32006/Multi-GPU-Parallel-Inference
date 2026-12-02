#!/usr/bin/env bash
# Usage: launchers/run_bench.sh TP PP [run_bench.py args...]
# Example: launchers/run_bench.sh 2 2 --preset large --micro-batches 4 --batch 16 --seq 512 --new-tokens 32 --dtype fp16
set -euo pipefail
TP=$1; PP=$2; shift 2
cd "$(dirname "$0")/.."
exec torchrun --standalone --nproc_per_node=$((TP*PP)) bench/run_bench.py --tp "$TP" --pp "$PP" "$@"
