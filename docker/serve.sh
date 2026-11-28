#!/usr/bin/env bash
# Container entrypoint: llama-server (LLM, CUDA) on localhost plus the pocket-voice WebSocket
# server. If either process exits, the container exits so the orchestrator restarts it.
set -euo pipefail

pkg=${POCKET_VOICE_PACKAGE:-/mnt/models}
if [[ ! -f "$pkg/config.json" ]]; then
  echo "no model package at $pkg (expected config.json); mount the pocket-voice-weights image there" >&2
  exit 1
fi
llm_file=$(python -c "import json; print(json.load(open('$pkg/config.json'))['llm']['file'])")
n_ctx=$(python -c "import json; print(json.load(open('$pkg/config.json'))['llm']['n_ctx'])")
parallel=${LLM_PARALLEL:-8}  # concurrent generations llama-server batches together

/app/llama-server \
  --model "$pkg/$llm_file" \
  --n-gpu-layers 999 \
  --parallel "$parallel" \
  --ctx-size $((n_ctx * parallel)) \
  --host 127.0.0.1 --port 8080 &
llm_pid=$!

python -m pocket_voice serve --package "$pkg" --llm-url http://127.0.0.1:8080 \
  --host 0.0.0.0 --port "${PORT:-8000}" &
app_pid=$!

trap 'kill -TERM $llm_pid $app_pid 2>/dev/null' TERM INT
status=0
wait -n $llm_pid $app_pid || status=$?
kill -TERM $llm_pid $app_pid 2>/dev/null || true
wait
exit $status
