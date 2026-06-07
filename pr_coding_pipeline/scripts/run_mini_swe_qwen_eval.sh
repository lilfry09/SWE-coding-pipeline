#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-pr-coding-pipeline}"
MODEL_PATH="${2:-/root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct}"
SUBSET="${3:-verified}"
SPLIT="${4:-test}"
SLICE_SPEC="${5:-0:1}"
MODEL_ALIAS="${6:-Qwen2.5-7B-Instruct}"
PORT="${7:-8000}"
WORKERS="${8:-1}"
START_VLLM="${START_VLLM:-1}"

PIPELINE_ROOT="/root/private_data/SWEagent_related/pr_coding_pipeline"
MINI_REPO="/root/private_data/SWEagent_related/mini-swe-agent"
OUT_DIR="${PIPELINE_ROOT}/data/mini_swe_eval_$(date +%Y%m%d_%H%M%S)"
VLLM_LOG="${OUT_DIR}/vllm.log"
RUNTIME_CFG_DIR="${PIPELINE_ROOT}/data/runtime_configs"
RUNTIME_REGISTRY="${RUNTIME_CFG_DIR}/litellm_registry_${MODEL_ALIAS}.json"
RUNTIME_CFG="${RUNTIME_CFG_DIR}/mini_swe_${MODEL_ALIAS}.yaml"
API_BASE="http://127.0.0.1:${PORT}/v1"

mkdir -p "${OUT_DIR}"
mkdir -p "${RUNTIME_CFG_DIR}"

cat > "${RUNTIME_REGISTRY}" <<EOF
{
  "${MODEL_ALIAS}": {
    "max_tokens": 4096,
    "input_cost_per_token": 0.0,
    "output_cost_per_token": 0.0,
    "litellm_provider": "hosted_vllm",
    "mode": "chat"
  }
}
EOF

cat > "${RUNTIME_CFG}" <<EOF
model:
  model_name: "hosted_vllm/${MODEL_ALIAS}"
  litellm_model_registry: "${RUNTIME_REGISTRY}"
  cost_tracking: "ignore_errors"
  model_kwargs:
    api_base: "${API_BASE}"
    api_key: "EMPTY"
    temperature: 0.0
    max_tokens: 4096
    drop_params: true
EOF

echo "[eval] env=${ENV_NAME}"
echo "[eval] model_path=${MODEL_PATH}"
echo "[eval] model_alias=${MODEL_ALIAS}"
echo "[eval] api_base=${API_BASE}"
echo "[eval] output=${OUT_DIR}"
echo "[eval] runtime_cfg=${RUNTIME_CFG}"

VLLM_PID=""
if [[ "${START_VLLM}" == "1" ]]; then
  echo "[eval] starting vLLM server..."
  conda run -n "${ENV_NAME}" vllm serve "${MODEL_PATH}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --served-model-name "${MODEL_ALIAS}" \
    >"${VLLM_LOG}" 2>&1 &
  VLLM_PID=$!
else
  echo "[eval] START_VLLM=${START_VLLM}, reusing existing vLLM server"
fi

cleanup() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
    echo "[eval] stopping vLLM (pid=${VLLM_PID})"
    kill "${VLLM_PID}" || true
  fi
}
trap cleanup EXIT

echo "[eval] waiting for vLLM readiness..."
for _ in $(seq 1 60); do
  if curl -fsS "${API_BASE}/models" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

if ! curl -fsS "${API_BASE}/models" >/dev/null 2>&1; then
  echo "[eval][error] vLLM not ready. check log: ${VLLM_LOG}"
  exit 1
fi

echo "[eval] running mini-swe-agent benchmark"
cd "${MINI_REPO}"
conda run -n "${ENV_NAME}" mini-extra swebench \
  -c swebench \
  -c "${RUNTIME_CFG}" \
  --output "${OUT_DIR}" \
  --subset "${SUBSET}" \
  --split "${SPLIT}" \
  --slice "${SLICE_SPEC}" \
  -w "${WORKERS}"

echo "[eval] finished"
echo "[eval] results: ${OUT_DIR}"
