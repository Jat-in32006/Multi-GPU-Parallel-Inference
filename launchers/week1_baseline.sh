#!/usr/bin/env bash
# PDF Week 1: topology check + environment record + single-GPU baseline. Run on the GPU machine.
# Usage: launchers/week1_baseline.sh [preset=large] [batch=16] [seq=512] [dtype=fp16]
set -euo pipefail
cd "$(dirname "$0")/.."
PRESET=${1:-large}; BATCH=${2:-16}; SEQ=${3:-512}; DTYPE=${4:-fp16}
D=$(date +%Y%m%d)
mkdir -p results
nvidia-smi | tee results/nvidia_smi_$D.txt
nvidia-smi topo -m | tee results/topology_$D.txt
python scripts/record_env.py > results/env_$D.json
# single-GPU reference baseline (pure PyTorch, no parallel code): prefill and generation
python bench/run_bench.py --impl reference --preset "$PRESET" --batch "$BATCH" --seq "$SEQ" --new-tokens 0  --dtype "$DTYPE" --label week1 --out results/week1_baseline.jsonl
python bench/run_bench.py --impl reference --preset "$PRESET" --batch "$BATCH" --seq "$SEQ" --new-tokens 32 --dtype "$DTYPE" --label week1 --out results/week1_baseline.jsonl
echo "Done. Commit results/ (raw logs) and fill docs/environment.md from results/env_$D.json."
