#!/usr/bin/env bash
set -u

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
LOCAL_DIR="${LOCAL_DIR:-/root/private_data/vllm_qwen/models/Qwen3-Coder-30B-A3B-Instruct}"
HF_HOME="${HF_HOME:-/root/private_data/vllm_qwen/.cache/huggingface}"
LOG_DIR="${LOG_DIR:-/root/private_data/system_cache/SWEagent_related/train_grpo/logs}"
SLEEP_SECONDS="${SLEEP_SECONDS:-60}"

mkdir -p "$LOCAL_DIR" "$HF_HOME" "$LOG_DIR"

attempt=1
while true; do
    stamp="$(date +%Y%m%d_%H%M%S)"
    log_file="$LOG_DIR/download_teacher_qwen3_coder_autoresume_${stamp}.log"
    echo "[$(date -Is)] attempt=${attempt} model=${MODEL_ID} local_dir=${LOCAL_DIR}" | tee -a "$log_file"

    if command -v hf >/dev/null 2>&1; then
        HF_HOME="$HF_HOME" hf download "$MODEL_ID" --local-dir "$LOCAL_DIR" 2>&1 | tee -a "$log_file"
    else
        HF_HOME="$HF_HOME" huggingface-cli download "$MODEL_ID" --local-dir "$LOCAL_DIR" 2>&1 | tee -a "$log_file"
    fi

    status="${PIPESTATUS[0]}"
    complete_shards="$(find "$LOCAL_DIR" -maxdepth 1 -name 'model-*.safetensors' 2>/dev/null | wc -l | tr -d ' ')"
    incomplete_shards="$(find "$LOCAL_DIR/.cache/huggingface/download" -type f -name '*.incomplete' 2>/dev/null | wc -l | tr -d ' ')"
    size="$(du -sh "$LOCAL_DIR" 2>/dev/null | awk '{print $1}')"

    echo "[$(date -Is)] status=${status} complete_shards=${complete_shards} incomplete_shards=${incomplete_shards} size=${size}" | tee -a "$log_file"

    if [[ "$status" == "0" && "$complete_shards" -ge 16 ]]; then
        echo "[$(date -Is)] download complete" | tee -a "$log_file"
        exit 0
    fi

    echo "[$(date -Is)] download incomplete, retrying after ${SLEEP_SECONDS}s" | tee -a "$log_file"
    attempt=$((attempt + 1))
    sleep "$SLEEP_SECONDS"
done
