#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

CONFIG_PATH="${CONFIG_PATH:-./config_code_sft_grpo.yaml}"
PYTHON_BIN="${PYTHON_BIN:-python}"
TRAIN_ENV="${TRAIN_ENV:-pr-coding-pipeline}"
INSTALL_DEPS="${INSTALL_DEPS:-0}"
PREPARE_DATA="${PREPARE_DATA:-1}"
EXEC_SOURCE="${EXEC_SOURCE:-custom-jsonl}"
EXEC_DATASET="${EXEC_DATASET:-mbpp}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
GPU_IDS="${GPU_IDS:-}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29502}"

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  if conda env list | awk '{print $1}' | grep -qx "$TRAIN_ENV"; then
    conda activate "$TRAIN_ENV"
  fi
fi

echo "[1/3] Checking executable-GRPO dependencies"
if [[ "$INSTALL_DEPS" == "1" ]]; then
  "$PYTHON_BIN" ensure_dependencies.py --config "$CONFIG_PATH" --profile grpo_exec --install
else
  "$PYTHON_BIN" ensure_dependencies.py --config "$CONFIG_PATH" --profile grpo_exec --check
fi

if [[ "$PREPARE_DATA" == "1" ]]; then
  echo "[2/3] Preparing executable GRPO data"
  "$PYTHON_BIN" prepare_exec_grpo_data.py --config "$CONFIG_PATH" --source "$EXEC_SOURCE" --dataset "$EXEC_DATASET"
else
  echo "[2/3] Skipping executable GRPO data preparation"
fi

echo "[3/3] Starting executable-reward GRPO"
if [[ "$NUM_PROCESSES" -gt 1 ]]; then
  echo "Launching GRPO with accelerate: NUM_PROCESSES=$NUM_PROCESSES GPU_IDS=${GPU_IDS:-all-visible}"
  LAUNCH_ARGS=(
    --multi_gpu
    --num_processes "$NUM_PROCESSES"
    --mixed_precision "$MIXED_PRECISION"
    --main_process_port "$MAIN_PROCESS_PORT"
  )
  if [[ -n "$GPU_IDS" ]]; then
    LAUNCH_ARGS+=(--gpu_ids "$GPU_IDS")
  fi
  "$PYTHON_BIN" -m accelerate.commands.launch \
    "${LAUNCH_ARGS[@]}" \
    "$ROOT_DIR/train_grpo_exec.py" --config "$CONFIG_PATH"
else
  if [[ -n "$GPU_IDS" ]]; then
    CUDA_VISIBLE_DEVICES="$GPU_IDS" "$PYTHON_BIN" train_grpo_exec.py --config "$CONFIG_PATH"
  else
    "$PYTHON_BIN" train_grpo_exec.py --config "$CONFIG_PATH"
  fi
fi
