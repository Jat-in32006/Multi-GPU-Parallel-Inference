#!/usr/bin/env bash
# One-time setup on the GPU machine.  UNTESTED on a GPU machine (written without GPU access): expect small fixes.
# 1) create a virtualenv  2) check PyTorch is the CUDA build  3) install requirements  4) build the dashboard  5) run the readiness check
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
[ -d .venv ] || "$PYTHON" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
if ! python -c "import torch" 2>/dev/null; then
  echo "PyTorch is not installed in .venv. Install the CUDA build from https://pytorch.org (pip command for your CUDA version)," >&2
  echo "then run this script again." >&2
  exit 1
fi
python -c "import torch; print('torch', torch.__version__, '| CUDA build', torch.version.cuda, '| GPUs visible:', torch.cuda.device_count())"
pip install -r requirements.txt -r requirements-server.txt
if command -v npm >/dev/null 2>&1; then
  (cd frontend && npm ci --no-audit --no-fund && npm run build)
else
  echo "npm not found: skipping the dashboard build (the API and all scripts still work; build it elsewhere or install Node 20+)."
fi
echo
python -m server.readiness || true
echo
echo "Next: launchers/serve.sh   (dashboard at http://127.0.0.1:8000, Readiness tab shows the same checks)"
echo "DeepSpeed / vLLM are optional and may need their own virtualenv: see requirements-gpu.txt and docs/runbook.md."
