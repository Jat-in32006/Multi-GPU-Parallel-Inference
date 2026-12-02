#!/usr/bin/env bash
# GPU/NCCL equivalence tests (fp32/fp16/bf16). UNTESTED when written; skipped automatically if too few GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest tests/test_gpu_nccl.py -q -rs
