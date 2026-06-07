#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${CONFIG:-$ROOT_DIR/config_code_sft_grpo.yaml}"
MODEL="${MODEL:-$ROOT_DIR/outputs/grpo_exec/qwen2.5_7b_instruct_direct_code/final}"
STAMP="${STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/$STAMP}"
GPU="${GPU:-0}"
RUN_MBPP="${RUN_MBPP:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
EVAL_PARALLEL="${EVAL_PARALLEL:-32}"
INCLUDE_CONTRACT="${INCLUDE_CONTRACT:-1}"
LIMIT="${LIMIT:-}"
RESUME="${RESUME:-0}"
DISABLE_THINKING="${DISABLE_THINKING:-0}"
CONCURRENCY="${CONCURRENCY:-1}"

mkdir -p "$OUT_ROOT"

COMMON_ARGS=(
  --model "$MODEL"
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

HUMANEVAL_SAMPLES="$OUT_ROOT/humaneval_samples.jsonl"
MBPP_SAMPLES="$OUT_ROOT/mbpp_samples.jsonl"
HUMANEVAL_GEN_LOG="$OUT_ROOT/humaneval.generate.log"
MBPP_GEN_LOG="$OUT_ROOT/mbpp.generate.log"
HUMANEVAL_EVAL_LOG="$OUT_ROOT/humaneval.eval.log"
MBPP_EVAL_LOG="$OUT_ROOT/mbpp.eval.log"

echo "Output root: $OUT_ROOT"
echo "Model: $MODEL"
echo "Generating direct-code HumanEval+ samples"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" "$ROOT_DIR/direct_code_evalplus.py" \
  "${COMMON_ARGS[@]}" \
  --dataset humaneval \
  --output "$HUMANEVAL_SAMPLES" \
  >"$HUMANEVAL_GEN_LOG" 2>&1

if [[ "$RUN_MBPP" == "1" ]]; then
  echo "Generating direct-code MBPP+ samples"
  CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" "$ROOT_DIR/direct_code_evalplus.py" \
    "${COMMON_ARGS[@]}" \
    --dataset mbpp \
    --output "$MBPP_SAMPLES" \
    >"$MBPP_GEN_LOG" 2>&1
fi

if [[ -n "$LIMIT" ]]; then
  echo "LIMIT=$LIMIT was set, so official EvalPlus scoring is skipped."
  exit 0
fi

echo "Running HumanEval+ evaluation"
"$PYTHON_BIN" -m evalplus.evaluate humaneval \
  --samples "$HUMANEVAL_SAMPLES" \
  --parallel "$EVAL_PARALLEL" \
  >"$HUMANEVAL_EVAL_LOG" 2>&1

if [[ "$RUN_MBPP" == "1" ]]; then
  echo "Running MBPP+ evaluation"
  "$PYTHON_BIN" -m evalplus.evaluate mbpp \
    --samples "$MBPP_SAMPLES" \
    --parallel "$EVAL_PARALLEL" \
    >"$MBPP_EVAL_LOG" 2>&1
fi

echo "Done. Logs are under $OUT_ROOT"
