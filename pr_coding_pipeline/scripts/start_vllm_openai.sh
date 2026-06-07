#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-pr-coding-pipeline}"
MODEL_PATH="${2:-/root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct}"
MODEL_ALIAS="${3:-Qwen2.5-7B-Instruct}"
PORT="${4:-8000}"
HOST="${5:-127.0.0.1}"
LOG_PATH="${6:-/root/private_data/SWEagent_related/pr_coding_pipeline/data/vllm_${MODEL_ALIAS}.log}"

mkdir -p "$(dirname "${LOG_PATH}")"

echo "[vllm] env=${ENV_NAME}"
echo "[vllm] model_path=${MODEL_PATH}"
echo "[vllm] model_alias=${MODEL_ALIAS}"
echo "[vllm] api_base=http://${HOST}:${PORT}/v1"
echo "[vllm] log=${LOG_PATH}"

conda run -n "${ENV_NAME}" vllm serve "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --served-model-name "${MODEL_ALIAS}" \
  >"${LOG_PATH}" 2>&1
