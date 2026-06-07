#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

CONFIG_PATH="${CONFIG_PATH:-./config_code_sft_grpo.yaml}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PUBLIC_INPUT="${PUBLIC_INPUT:-}"
PUBLIC_LIMIT="${PUBLIC_LIMIT:-}"
PR_INPUT="${PR_INPUT:-}"
PR_LIMIT="${PR_LIMIT:-}"
MAX_TOTAL="${MAX_TOTAL:-}"
PUBLIC_RATIO="${PUBLIC_RATIO:-}"

echo "[1/3] Preparing public code SFT source"
PUBLIC_ARGS=(--config "$CONFIG_PATH")
if [[ -n "$PUBLIC_INPUT" ]]; then
  PUBLIC_ARGS+=(--input "$PUBLIC_INPUT")
fi
if [[ -n "$PUBLIC_LIMIT" ]]; then
  PUBLIC_ARGS+=(--limit "$PUBLIC_LIMIT")
fi
"$PYTHON_BIN" prepare_public_code_data.py "${PUBLIC_ARGS[@]}"

echo "[2/3] Preparing PR pipeline SFT source"
PR_ARGS=(--config "$CONFIG_PATH")
if [[ -n "$PR_INPUT" ]]; then
  PR_ARGS+=(--input "$PR_INPUT")
fi
if [[ -n "$PR_LIMIT" ]]; then
  PR_ARGS+=(--limit "$PR_LIMIT")
fi
"$PYTHON_BIN" convert_pr_pipeline_to_sft.py "${PR_ARGS[@]}"

echo "[3/3] Mixing SFT sources"
MIX_ARGS=(--config "$CONFIG_PATH")
if [[ -n "$MAX_TOTAL" ]]; then
  MIX_ARGS+=(--max-total "$MAX_TOTAL")
fi
if [[ -n "$PUBLIC_RATIO" ]]; then
  MIX_ARGS+=(--public-ratio "$PUBLIC_RATIO")
fi
"$PYTHON_BIN" mix_sft_sources.py "${MIX_ARGS[@]}"
