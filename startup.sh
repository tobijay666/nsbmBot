#!/usr/bin/env bash
set -euo pipefail

# NSBM Faculty of Computing Bot — Local Startup Script (macOS, Linux & Windows Git Bash)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
elif [ -x ".venv/Scripts/python.exe" ]; then
  PYTHON_BIN=".venv/Scripts/python.exe"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  PYTHON_BIN="python"
fi

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

echo "Using Python: $PYTHON_BIN"

# 1. Start API service (:8000)
"$PYTHON_BIN" -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000 --reload &
PIDS+=($!)

# 2. Start STT service (:8100)
"$PYTHON_BIN" -m uvicorn services.stt.main:app --host 127.0.0.1 --port 8100 &
PIDS+=($!)

# 3. Start TTS service (:8200)
"$PYTHON_BIN" -m uvicorn services.tts.main:app --host 127.0.0.1 --port 8200 &
PIDS+=($!)

# 4. Start static Web UI (:8080)
"$PYTHON_BIN" -m http.server 8080 --bind 127.0.0.1 --directory services/web &
PIDS+=($!)

echo "NSBM Bot running -> Web UI: http://127.0.0.1:8080 | API: http://127.0.0.1:8000"
echo "Press Ctrl+C to stop all services."

wait
