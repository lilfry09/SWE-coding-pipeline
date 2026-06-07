#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
TRAIN_ENV="${TRAIN_ENV:-pr-coding-pipeline}"
CONFIG="${CONFIG:-$ROOT_DIR/config_qwen3_8b_opd_grpo.yaml}"
GPU="${GPU:-0}"
RUN_MBPP="${RUN_MBPP:-1}"
LIMIT="${LIMIT:-}"
RESUME="${RESUME:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
EVAL_PARALLEL="${EVAL_PARALLEL:-32}"
STAMP_PREFIX="${STAMP_PREFIX:-qwen3_8b_opd_grpo_compare_$(date -u +%Y%m%d_%H%M%S)}"

BASE_MODEL="${BASE_MODEL:-/root/private_data/vllm_qwen/models/Qwen3-8B}"
OPD_ADAPTER="${OPD_ADAPTER:-/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/qwen3_8b_code_opsd_target400_100step_tok1024_20260511_101525}"
OPD_GRPO_MODEL="${OPD_GRPO_MODEL:-/root/private_data/system_cache/SWEagent_related/train_grpo/outputs/grpo_exec/qwen3_8b_opd_target400_behavior_penalty_grpo/final}"
BASE_GRPO_MODEL="${BASE_GRPO_MODEL:-/root/private_data/system_cache/SWEagent_related/train_grpo/outputs/grpo_exec/qwen3_8b_base_target400_behavior_penalty_grpo/final}"

RUN_BASE="${RUN_BASE:-1}"
RUN_OPD="${RUN_OPD:-1}"
RUN_OPD_GRPO="${RUN_OPD_GRPO:-1}"
RUN_BASE_GRPO="${RUN_BASE_GRPO:-0}"

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  if conda env list | awk '{print $1}' | grep -qx "$TRAIN_ENV"; then
    conda activate "$TRAIN_ENV"
  fi
fi

run_eval() {
  local label="$1"
  local model="$2"
  if [[ ! -e "$model" ]]; then
    echo "Skipping $label: model path does not exist: $model" >&2
    return 0
  fi

  local stamp="${STAMP_PREFIX}_${label}"
  echo "Evaluating $label: $model"
  PYTHON_BIN="$PYTHON_BIN" \
  CONFIG="$CONFIG" \
  MODEL="$model" \
  STAMP="$stamp" \
  GPU="$GPU" \
  RUN_MBPP="$RUN_MBPP" \
  LIMIT="$LIMIT" \
  RESUME="$RESUME" \
  MAX_NEW_TOKENS="$MAX_NEW_TOKENS" \
  EVAL_PARALLEL="$EVAL_PARALLEL" \
  DISABLE_THINKING=1 \
    "$ROOT_DIR/run_direct_code_evalplus.sh"

  if [[ -z "$LIMIT" ]]; then
    "$PYTHON_BIN" summarize_evalplus.py \
      --run-dir "/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/$stamp" \
      --model-path "$model"
  fi
}

[[ "$RUN_BASE" == "1" ]] && run_eval "base" "$BASE_MODEL"
[[ "$RUN_OPD" == "1" ]] && run_eval "opd" "$OPD_ADAPTER"
[[ "$RUN_OPD_GRPO" == "1" ]] && run_eval "opd_grpo" "$OPD_GRPO_MODEL"
[[ "$RUN_BASE_GRPO" == "1" ]] && run_eval "base_grpo" "$BASE_GRPO_MODEL"

echo "EvalPlus comparison complete: $STAMP_PREFIX"
