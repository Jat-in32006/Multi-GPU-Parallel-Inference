#!/usr/bin/env bash
# ONE COMMAND on the GPU machine: detect hardware -> decide -> correctness gate -> benchmarks -> analysis -> live dashboard.
#   launchers/autopilot.sh                 # then open http://127.0.0.1:8000 (Autopilot tab shows live progress)
#   launchers/autopilot.sh --assume 4x24:nvlink --dry-run     # preview what it would do on a hypothetical machine
# UNTESTED on a GPU machine (written without GPU access). The one thing it cannot install for you is the CUDA build of PyTorch
# for your driver; every GPU image already has it.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
if ! python -c "import torch" 2>/dev/null; then
  echo "PyTorch is not installed. Install the CUDA build for your driver from https://pytorch.org and run this again." >&2
  exit 1
fi
python - <<'PY'
import torch
print(f"torch {torch.__version__} | CUDA build {torch.version.cuda} | GPUs visible: {torch.cuda.device_count()}")
if not torch.cuda.is_available():
    print("NOTE: no CUDA GPU visible. The autopilot will stop and say it is waiting for GPU access (use --rehearsal for a CPU dry run).")
PY
python -c "import fastapi, uvicorn, transformers" 2>/dev/null || pip install -q -r requirements.txt -r requirements-server.txt
if [ ! -f frontend/dist/index.html ] && command -v npm >/dev/null 2>&1; then
  (cd frontend && npm ci --no-audit --no-fund && npm run build)
fi
# a preview (--dry-run) returns when done; a real or rehearsal run keeps the live dashboard up afterwards
SERVE=(--serve)
for a in "$@"; do [ "$a" = "--dry-run" ] && SERVE=(); done
exec python bench/autopilot.py ${SERVE[@]+"${SERVE[@]}"} "$@"
