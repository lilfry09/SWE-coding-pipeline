#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
TRAIN_ENV="${TRAIN_ENV:-pr-coding-pipeline}"
GPU_IDS="${GPU_IDS:-0}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
MIX_MODE="${MIX_MODE:-teacher}"
EVAL_AFTER="${EVAL_AFTER:-0}"
DISABLE_THINKING="${DISABLE_THINKING:-1}"
RUN_MBPP="${RUN_MBPP:-1}"
STAMP="${STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
TEACHER_EVALPLUS_RUN_DIR="${TEACHER_EVALPLUS_RUN_DIR:-/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/qwen3_coder_30b_vllm_c4_fixed_20260511_083046}"
SCORED_ROLLOUTS="${SCORED_ROLLOUTS:-}"
NO_EVALPLUS_TEACHER="${NO_EVALPLUS_TEACHER:-0}"
MAX_TEACHER_SAMPLES="${MAX_TEACHER_SAMPLES:-}"
MAX_STRICT_SAMPLES="${MAX_STRICT_SAMPLES:-}"

if [[ "$MIX_MODE" == "strict_mix" ]]; then
  CONFIG_PATH="${CONFIG_PATH:-./config_qwen3_8b_teacher_verified_strict_mix_sft.yaml}"
  STRICT_MIX_RATIO="${STRICT_MIX_RATIO:-1.0}"
else
  CONFIG_PATH="${CONFIG_PATH:-./config_qwen3_8b_teacher_verified_sft.yaml}"
  STRICT_MIX_RATIO="${STRICT_MIX_RATIO:-0.0}"
fi

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  if conda env list | awk '{print $1}' | grep -qx "$TRAIN_ENV"; then
    conda activate "$TRAIN_ENV"
  fi
fi

TRAIN_DATA="$("$PYTHON_BIN" - <<PY
from simple_training_utils import load_config, resolve_path
cfg = load_config("$CONFIG_PATH")
print(resolve_path(cfg["data"]["sft_train_output"]))
PY
)"
VAL_DATA="$("$PYTHON_BIN" - <<PY
from simple_training_utils import load_config, resolve_path
cfg = load_config("$CONFIG_PATH")
print(resolve_path(cfg["data"]["sft_val_output"]))
PY
)"
OUTPUT_DIR="$("$PYTHON_BIN" - <<PY
from simple_training_utils import load_config, resolve_path
cfg = load_config("$CONFIG_PATH")
print(resolve_path(cfg["sft"]["output_dir"]))
PY
)"

PREP_ARGS=(
  --config "$CONFIG_PATH"
  --teacher-evalplus-run-dir "$TEACHER_EVALPLUS_RUN_DIR"
  --train-output "$TRAIN_DATA"
  --val-output "$VAL_DATA"
  --strict-mix-ratio "$STRICT_MIX_RATIO"
  --dedupe-by-task
)
if [[ "$NO_EVALPLUS_TEACHER" == "1" ]]; then
  PREP_ARGS+=(--no-evalplus-teacher)
fi
if [[ -n "$SCORED_ROLLOUTS" ]]; then
  # shellcheck disable=SC2206
  ROLLOUT_ARRAY=($SCORED_ROLLOUTS)
  PREP_ARGS+=(--scored-rollouts "${ROLLOUT_ARRAY[@]}")
fi
if [[ -n "$MAX_TEACHER_SAMPLES" ]]; then
  PREP_ARGS+=(--max-teacher-samples "$MAX_TEACHER_SAMPLES")
fi
if [[ -n "$MAX_STRICT_SAMPLES" ]]; then
  PREP_ARGS+=(--max-strict-samples "$MAX_STRICT_SAMPLES")
fi

echo "[1/3] Preparing verified teacher SFT data"
"$PYTHON_BIN" prepare_teacher_verified_sft_data.py "${PREP_ARGS[@]}"

echo "[2/3] Training Qwen3-8B SFT adapter"
PREPARE_DATA=0 CONFIG_PATH="$CONFIG_PATH" GPU_IDS="$GPU_IDS" NUM_PROCESSES="$NUM_PROCESSES" \
  ./run_code_sft_training.sh

if [[ "$EVAL_AFTER" != "1" ]]; then
  echo "[3/3] Skipping EvalPlus evaluation; set EVAL_AFTER=1 to run it."
  echo "Adapter: $OUTPUT_DIR/final"
  exit 0
fi

echo "[3/3] Running EvalPlus evaluation"
OUT_ROOT="/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/${MIX_MODE}_teacher_verified_sft_${STAMP}"
CONFIG="$CONFIG_PATH" MODEL="$OUTPUT_DIR/final" OUT_ROOT="$OUT_ROOT" GPU="${GPU_IDS%%,*}" \
  RUN_MBPP="$RUN_MBPP" DISABLE_THINKING="$DISABLE_THINKING" ./run_direct_code_evalplus.sh
"$PYTHON_BIN" summarize_evalplus.py --run-dir "$OUT_ROOT" --model-path "$OUTPUT_DIR/final"
