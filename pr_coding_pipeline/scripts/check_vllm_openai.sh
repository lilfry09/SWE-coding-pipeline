#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-8000}"
HOST="${2:-127.0.0.1}"
MODEL_ALIAS="${3:-Qwen2.5-7B-Instruct}"
API_BASE="http://${HOST}:${PORT}/v1"

echo "[check] ${API_BASE}/models"
curl -fsS "${API_BASE}/models" | python -m json.tool

echo "[check] chat completion smoke test"
curl -fsS "${API_BASE}/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"${MODEL_ALIAS}"'",
    "messages": [
      {"role": "user", "content": "Say ok"}
    ],
    "temperature": 0,
    "max_tokens": 16
  }' | python -m json.tool
