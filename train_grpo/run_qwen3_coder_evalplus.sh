#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${CONFIG:-$ROOT_DIR/config_code_sft_grpo.yaml}"
MODEL_PATH="${MODEL_PATH:-/root/private_data/vllm_qwen/models/Qwen3-Coder-30B-A3B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-Coder-30B-A3B-Instruct}"
API_BASE="${API_BASE:-http://127.0.0.1:8010/v1}"
STAMP="${STAMP:-qwen3_coder_$(date -u +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/$STAMP}"
RUN_MBPP="${RUN_MBPP:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
EVAL_PARALLEL="${EVAL_PARALLEL:-32}"
INCLUDE_CONTRACT="${INCLUDE_CONTRACT:-1}"
CONCURRENCY="${CONCURRENCY:-1}"
DISABLE_THINKING="${DISABLE_THINKING:-0}"
LIMIT="${LIMIT:-}"
RESUME="${RESUME:-0}"

mkdir -p "$OUT_ROOT"

COMMON_ARGS=(
  --model "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
  --api-base "$API_BASE"
  --config "$CONFIG"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --temperature 0.0
  --top-p 1.0
  --concurrency "$CONCURRENCY"
)
if [[ "$INCLUDE_CONTRACT" == "1" ]]; then
  COMMON_ARGS+=(--include-contract)
fi
if [[ -n "$LIMIT" ]]; then
  COMMON_ARGS+=(--limit "$LIMIT")
fi
if [[ "$RESUME" == "1" ]]; then
  COMMON_ARGS+=(--resume)
fi
if [[ "$DISABLE_THINKING" == "1" ]]; then
  COMMON_ARGS+=(--disable-thinking)
fi

echo "Output root: $OUT_ROOT"
echo "API base: $API_BASE"
echo "Served model: $SERVED_MODEL_NAME"

"$PYTHON_BIN" "$ROOT_DIR/direct_code_evalplus.py" \
  "${COMMON_ARGS[@]}" \
  --dataset humaneval \
  --output "$OUT_ROOT/humaneval_samples.jsonl" \
  >"$OUT_ROOT/humaneval.generate.log" 2>&1

if [[ "$RUN_MBPP" == "1" ]]; then
  "$PYTHON_BIN" "$ROOT_DIR/direct_code_evalplus.py" \
    "${COMMON_ARGS[@]}" \
    --dataset mbpp \
    --output "$OUT_ROOT/mbpp_samples.jsonl" \
    >"$OUT_ROOT/mbpp.generate.log" 2>&1
fi

if [[ -n "$LIMIT" ]]; then
  echo "LIMIT=$LIMIT was set, so official EvalPlus scoring is skipped."
  "$PYTHON_BIN" "$ROOT_DIR/summarize_evalplus.py" --run-dir "$OUT_ROOT" --model-path "$MODEL_PATH"
  exit 0
fi

"$PYTHON_BIN" -m evalplus.evaluate humaneval \
  --samples "$OUT_ROOT/humaneval_samples.jsonl" \
  --parallel "$EVAL_PARALLEL" \
  >"$OUT_ROOT/humaneval.eval.log" 2>&1

if [[ "$RUN_MBPP" == "1" ]]; then
  "$PYTHON_BIN" -m evalplus.evaluate mbpp \
    --samples "$OUT_ROOT/mbpp_samples.jsonl" \
    --parallel "$EVAL_PARALLEL" \
    >"$OUT_ROOT/mbpp.eval.log" 2>&1
fi

"$PYTHON_BIN" "$ROOT_DIR/summarize_evalplus.py" --run-dir "$OUT_ROOT" --model-path "$MODEL_PATH"
echo "Done. Logs are under $OUT_ROOT"
