#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-pr-coding-pipeline}"
MINI_REPO="/root/private_data/SWEagent_related/mini-swe-agent"

echo "[setup] target conda env: ${ENV_NAME}"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "[setup][error] conda env ${ENV_NAME} not found"
  echo "[setup][hint] create it first: conda create -y -n ${ENV_NAME} python=3.10"
  exit 1
fi

echo "[setup] installing mini-swe-agent and runtime deps into ${ENV_NAME}"
conda run -n "${ENV_NAME}" python -m pip install --upgrade pip
conda run -n "${ENV_NAME}" python -m pip install -e "${MINI_REPO}" vllm

echo "[setup] done"
echo "[setup] next: bash scripts/run_mini_swe_qwen_eval.sh ${ENV_NAME}"
