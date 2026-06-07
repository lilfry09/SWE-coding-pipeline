#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODEL_ROOT="${MODEL_ROOT:-./outputs/grpo_exec/qwen2.5_7b_instruct_direct_code_apps_taco_target400_behavior_penalty_grpo}"
STAMP_PREFIX="${STAMP_PREFIX:-checkpoint_sweep_$(date -u +%Y%m%d_%H%M%S)}"
RUN_MBPP="${RUN_MBPP:-1}"
GPU="${GPU:-0}"
LIMIT="${LIMIT:-}"
RESUME="${RESUME:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
EVAL_PARALLEL="${EVAL_PARALLEL:-32}"

mapfile -t MODELS < <(
  find "$MODEL_ROOT" -maxdepth 1 -type d \( -name 'checkpoint-*' -o -name 'final' \) \
    | sort -V
)

if [[ "${#MODELS[@]}" -eq 0 ]]; then
  echo "No checkpoint/final directories found under $MODEL_ROOT" >&2
  exit 1
fi

for model_dir in "${MODELS[@]}"; do
  name="$(basename "$model_dir")"
  stamp="${STAMP_PREFIX}_${name}"
  echo "Evaluating $model_dir -> $stamp"
  STAMP="$stamp" \
  MODEL="$model_dir" \
  RUN_MBPP="$RUN_MBPP" \
  GPU="$GPU" \
  LIMIT="$LIMIT" \
  RESUME="$RESUME" \
  MAX_NEW_TOKENS="$MAX_NEW_TOKENS" \
  EVAL_PARALLEL="$EVAL_PARALLEL" \
    ./run_direct_code_evalplus.sh

  run_dir="/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/$stamp"
  python summarize_evalplus.py --run-dir "$run_dir" --model-path "$model_dir"
done

echo "Checkpoint EvalPlus sweep complete: $STAMP_PREFIX"
