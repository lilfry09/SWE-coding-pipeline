#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
TRAIN_ENV="${TRAIN_ENV:-pr-coding-pipeline}"
CONFIG="${CONFIG:-./config_qwen3_8b_sanitized_fullcode_opd_grpo_beta0.yaml}"
INPUT="${INPUT:-./datasets/code_exec_external_apps_taco_target400_passrate_train.jsonl}"
STAMP="${STAMP:-qwen3_coder_target400_passrate_rollout_$(date -u +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-/root/private_data/system_cache/SWEagent_related/train_grpo/rollouts/$STAMP}"
API_BASE="${API_BASE:-http://127.0.0.1:8010/v1}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-Coder-30B-A3B-Instruct}"
SAMPLES_PER_TASK="${SAMPLES_PER_TASK:-4}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
TEMPERATURE="${TEMPERATURE:-0.8}"
TOP_P="${TOP_P:-0.95}"
CONCURRENCY="${CONCURRENCY:-1}"
LIMIT="${LIMIT:-}"
RESUME="${RESUME:-0}"

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  if conda env list | awk '{print $1}' | grep -qx "$TRAIN_ENV"; then
    conda activate "$TRAIN_ENV"
  fi
fi

TRAIN_LINES="$(wc -l < "$INPUT" | tr -d ' ')"
if [[ -z "$LIMIT" && "$TRAIN_LINES" != "400" ]]; then
  echo "ERROR: expected target400 train input to have 400 rows, got ${TRAIN_LINES}" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

ROLLOUT_ARGS=(
  --config "$CONFIG"
  --input "$INPUT"
  --output "$OUT_DIR/rollouts.jsonl"
  --api-base "$API_BASE"
  --served-model-name "$SERVED_MODEL_NAME"
  --samples-per-task "$SAMPLES_PER_TASK"
  --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --concurrency "$CONCURRENCY"
  --disable-thinking
)
if [[ -n "$LIMIT" ]]; then
  ROLLOUT_ARGS+=(--limit "$LIMIT")
fi
if [[ "$RESUME" == "1" ]]; then
  ROLLOUT_ARGS+=(--resume)
fi

"$PYTHON_BIN" rollout_vllm.py "${ROLLOUT_ARGS[@]}" >"$OUT_DIR/rollout.log" 2>&1
"$PYTHON_BIN" score_rollouts.py \
  --config "$CONFIG" \
  --input "$OUT_DIR/rollouts.jsonl" \
  --output "$OUT_DIR/scored_rollouts.jsonl" \
  --summary-output "$OUT_DIR/summary.json" \
  >"$OUT_DIR/score.log" 2>&1

echo "Teacher rollout output: $OUT_DIR/rollouts.jsonl"
echo "Scored output: $OUT_DIR/scored_rollouts.jsonl"
echo "Summary: $OUT_DIR/summary.json"
