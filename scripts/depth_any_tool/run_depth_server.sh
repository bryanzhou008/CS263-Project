#!/bin/bash
set -euo pipefail

# This locates the folder where your code lives
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT_DIR"

export PYTORCH_ENABLE_MPS_FALLBACK=1

# We use 8004 because SAM3 is already using 8003
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8004}"

echo "Starting Depth Anything V2 Server on $HOST:$PORT..."

# Launches the FastAPI app from your depth_server.py file
exec uvicorn depth_server:app --host "$HOST" --port "$PORT"
