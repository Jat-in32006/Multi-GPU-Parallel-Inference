#!/usr/bin/env bash
# Start the dashboard backend (and the built frontend, if frontend/dist exists).
# Usage: launchers/serve.sh [host=127.0.0.1] [port=8000]
# A non-local host REQUIRES MGPU_TOKEN (clients send it as header X-Token); the job endpoint launches benchmarks.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=${1:-127.0.0.1}; PORT=${2:-8000}
case "$HOST" in 127.0.0.1|localhost|::1) ;; *) [ -n "${MGPU_TOKEN:-}" ] || { echo "refusing to bind $HOST without MGPU_TOKEN" >&2; exit 1; };; esac
exec python -m uvicorn server.app:app --host "$HOST" --port "$PORT"
