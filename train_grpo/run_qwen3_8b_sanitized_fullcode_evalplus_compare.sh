#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
TRAIN_ENV="${TRAIN_ENV:-pr-coding-pipeline}"
CONFIG="${CONFIG:-$ROOT_DIR/config_qwen3_8b_sanitized_fullcode_opd_grpo_beta0.yaml}"
GPU="${GPU:-0}"
RUN_MBPP="${RUN_MBPP:-1}"
LIMIT="${LIMIT:-}"
RESUME="${RESUME:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
EVAL_PARALLEL="${EVAL_PARALLEL:-32}"
STAMP_PREFIX="${STAMP_PREFIX:-qwen3_8b_sanitized_fullcode_compare_$(date -u +%Y%m%d_%H%M%S)}"

BASE_MODEL="${BASE_MODEL:-/root/private_data/vllm_qwen/models/Qwen3-8B}"
SHORT32_OPD_ADAPTER="${SHORT32_OPD_ADAPTER:-/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/qwen3_8b_code_opsd_target400_100step_20260509_030751}"
TOK1024_EVALPLUS_OPD_ADAPTER="${TOK1024_EVALPLUS_OPD_ADAPTER:-/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/qwen3_8b_code_opsd_target400_100step_tok1024_20260511_101525}"
SANITIZED_FULLCODE_OPD_ADAPTER="${SANITIZED_FULLCODE_OPD_ADAPTER:-/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/sanitized_fullcode_apps_taco_target400_tok1024}"
BASE_GRPO_MODEL="${BASE_GRPO_MODEL:-/root/private_data/system_cache/SWEagent_related/train_grpo/outputs/grpo_exec/qwen3_8b_base_target400_beta0_grpo/final}"
SANITIZED_FULLCODE_OPD_GRPO_BETA0_MODEL="${SANITIZED_FULLCODE_OPD_GRPO_BETA0_MODEL:-/root/private_data/system_cache/SWEagent_related/train_grpo/outputs/grpo_exec/qwen3_8b_sanitized_fullcode_opd_target400_beta0/final}"

RUN_BASE="${RUN_BASE:-1}"
RUN_SHORT32_OPD="${RUN_SHORT32_OPD:-1}"
RUN_TOK1024_EVALPLUS_OPD="${RUN_TOK1024_EVALPLUS_OPD:-1}"
RUN_SANITIZED_FULLCODE_OPD="${RUN_SANITIZED_FULLCODE_OPD:-1}"
RUN_BASE_GRPO="${RUN_BASE_GRPO:-1}"
RUN_SANITIZED_FULLCODE_OPD_GRPO_BETA0="${RUN_SANITIZED_FULLCODE_OPD_GRPO_BETA0:-1}"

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
[[ "$RUN_SHORT32_OPD" == "1" ]] && run_eval "short32_opd" "$SHORT32_OPD_ADAPTER"
[[ "$RUN_TOK1024_EVALPLUS_OPD" == "1" ]] && run_eval "tok1024_evalplus_opd" "$TOK1024_EVALPLUS_OPD_ADAPTER"
[[ "$RUN_SANITIZED_FULLCODE_OPD" == "1" ]] && run_eval "sanitized_fullcode_opd" "$SANITIZED_FULLCODE_OPD_ADAPTER"
[[ "$RUN_BASE_GRPO" == "1" ]] && run_eval "base_grpo" "$BASE_GRPO_MODEL"
[[ "$RUN_SANITIZED_FULLCODE_OPD_GRPO_BETA0" == "1" ]] && run_eval "sanitized_fullcode_opd_grpo_beta0" "$SANITIZED_FULLCODE_OPD_GRPO_BETA0_MODEL"

echo "EvalPlus comparison complete: $STAMP_PREFIX"
