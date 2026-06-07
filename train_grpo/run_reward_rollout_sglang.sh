#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${CONFIG:-./config_code_sft_grpo_apps_taco_behavior_penalty_grpo.yaml}"
INPUT="${INPUT:-./datasets/code_exec_external_apps_taco_target400_behavior_train.jsonl}"
STAMP="${STAMP:-sglang_reward_rollout_$(date -u +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-/root/private_data/system_cache/SWEagent_related/train_grpo/rollouts/$STAMP}"
API_BASE="${API_BASE:-http://127.0.0.1:8010/v1}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen2.5-7B-Instruct}"
SAMPLES_PER_TASK="${SAMPLES_PER_TASK:-4}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-300}"
CONCURRENCY="${CONCURRENCY:-1}"
LIMIT="${LIMIT:-}"
RESUME="${RESUME:-0}"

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
  --timeout-seconds "$TIMEOUT_SECONDS"
  --concurrency "$CONCURRENCY"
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

echo "Backend: SGLang OpenAI-compatible API"
echo "API base: $API_BASE"
echo "Rollout output: $OUT_DIR/rollouts.jsonl"
echo "Scored output: $OUT_DIR/scored_rollouts.jsonl"
echo "Summary: $OUT_DIR/summary.json"
