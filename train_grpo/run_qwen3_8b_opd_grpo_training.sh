#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

MODE="${MODE:-opd}"
PYTHON_BIN="${PYTHON_BIN:-python}"
TRAIN_ENV="${TRAIN_ENV:-pr-coding-pipeline}"
NUM_PROCESSES="${NUM_PROCESSES:-2}"
GPU_IDS="${GPU_IDS:-0,1}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29512}"
PREPARE_DATA="${PREPARE_DATA:-0}"
INSTALL_DEPS="${INSTALL_DEPS:-0}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"

if [[ "$MODE" == "opd" ]]; then
  CONFIG_PATH="${CONFIG_PATH:-./config_qwen3_8b_opd_grpo.yaml}"
elif [[ "$MODE" == "base" ]]; then
  CONFIG_PATH="${CONFIG_PATH:-./config_qwen3_8b_base_grpo.yaml}"
else
  echo "MODE must be 'opd' or 'base' (got: $MODE)" >&2
  exit 2
fi

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  if conda env list | awk '{print $1}' | grep -qx "$TRAIN_ENV"; then
    conda activate "$TRAIN_ENV"
  fi
fi

echo "Qwen3-8B ${MODE} GRPO launch"
echo "  CONFIG_PATH=$CONFIG_PATH"
echo "  PYTHON=$("$PYTHON_BIN" -c 'import sys; print(sys.executable)')"
echo "  NUM_PROCESSES=$NUM_PROCESSES"
echo "  GPU_IDS=$GPU_IDS"
echo "  RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-<none>}"

if [[ "$INSTALL_DEPS" == "1" ]]; then
  "$PYTHON_BIN" ensure_dependencies.py --config "$CONFIG_PATH" --profile grpo_exec --install
else
  "$PYTHON_BIN" ensure_dependencies.py --config "$CONFIG_PATH" --profile grpo_exec --check
fi

if [[ "$PREPARE_DATA" == "1" ]]; then
  "$PYTHON_BIN" prepare_exec_grpo_data.py --config "$CONFIG_PATH" --source custom-jsonl --dataset mbpp
fi

TRAIN_ARGS=(--config "$CONFIG_PATH")
if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
  TRAIN_ARGS+=(--resume-from-checkpoint "$RESUME_FROM_CHECKPOINT")
fi

"$PYTHON_BIN" -m accelerate.commands.launch \
  --multi_gpu \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision "$MIXED_PRECISION" \
  --main_process_port "$MAIN_PROCESS_PORT" \
  --gpu_ids "$GPU_IDS" \
  "$ROOT_DIR/train_grpo_exec.py" "${TRAIN_ARGS[@]}"
