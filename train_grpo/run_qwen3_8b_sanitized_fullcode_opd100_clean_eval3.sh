#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPSD_ROOT="${OPSD_ROOT:-/root/private_data/OPSD}"
PYTHON_BIN="${PYTHON_BIN:-python}"
TRAIN_ENV="${TRAIN_ENV:-pr-coding-pipeline}"
GPU_IDS="${GPU_IDS:-0,1}"
GPU0="${GPU0:-${GPU_IDS%%,*}}"
GPU1="${GPU1:-${GPU_IDS##*,}}"

RAW_TRAIN="${RAW_TRAIN:-$ROOT_DIR/datasets/code_exec_external_apps_taco_target400_passrate_train.jsonl}"
RAW_VAL="${RAW_VAL:-$ROOT_DIR/datasets/code_exec_external_apps_taco_target400_passrate_val.jsonl}"
BASE_MODEL="${BASE_MODEL:-/root/private_data/vllm_qwen/models/Qwen3-8B}"
TEACHER_MODEL="${TEACHER_MODEL:-/root/private_data/vllm_qwen/models/Qwen3-Coder-30B-A3B-Instruct}"

STAMP="${STAMP:-qwen3_8b_sanitized_fullcode_opd100_clean_eval3_$(date -u +%Y%m%d_%H%M%S)}"
WORK_DIR="${WORK_DIR:-/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/$STAMP}"
METRICS_JSONL="$WORK_DIR/teacher_aligned_metrics.jsonl"
METRICS_REPORT="$WORK_DIR/teacher_aligned_metrics.summary.json"
SELECTED_TRAIN="$WORK_DIR/code_exec_external_apps_taco_target400_teacher_aligned_train.jsonl"
SELECTED_REPORT="$WORK_DIR/code_exec_external_apps_taco_target400_teacher_aligned_train.selection_report.json"
FILTERED_VAL="$WORK_DIR/code_exec_external_apps_taco_target400_teacher_aligned_val.jsonl"

RUN_CONFIG="${RUN_CONFIG:-sanitized_fullcode_teacher_aligned_apps_taco_target400_100step_tok1024_lr2e6}"
OPD_OUT_DIR="${OPD_OUT_DIR:-$WORK_DIR/opd100}"
OPD_MODEL_DIR="$OPD_OUT_DIR/$RUN_CONFIG"
MERGED_LCB_MODEL_DIR="${MERGED_LCB_MODEL_DIR:-$WORK_DIR/merged_qwen3_8b_opd100_for_lcb}"

EVALPLUS_STAMP="${EVALPLUS_STAMP:-${STAMP}_evalplus}"
EVALPLUS_OUT_ROOT="${EVALPLUS_OUT_ROOT:-/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/$EVALPLUS_STAMP}"
EVALPLUS_CONFIG="${EVALPLUS_CONFIG:-$ROOT_DIR/config_qwen3_8b_sanitized_fullcode_opd_grpo_beta0.yaml}"
LCB_OUT_ROOT="${LCB_OUT_ROOT:-/root/private_data/system_cache/LiveCodeBench/output/Qwen3-8B-OPD100-PureCode}"
LCB_LOG_ROOT="${LCB_LOG_ROOT:-/root/private_data/system_cache/LiveCodeBench/logs}"

MIN_OVERLAP="${MIN_OVERLAP:-0.15}"
MIN_TEACHER_ADVANTAGE="${MIN_TEACHER_ADVANTAGE:-0.0}"
MIN_COMPILE_RATE="${MIN_COMPILE_RATE:-0.01}"
MIN_PUBLIC_OR_PLUS_PASS_RATE="${MIN_PUBLIC_OR_PLUS_PASS_RATE:-0.125}"

OPD_TOPK_STRATEGY="${OPD_TOPK_STRATEGY:-union}"
OPD_TOPK_WEIGHT_MODE="${OPD_TOPK_WEIGHT_MODE:-teacher_p}"
OPD_TOP_K="${OPD_TOP_K:-16}"
PROBE_TEMPERATURE="${PROBE_TEMPERATURE:-0.8}"
PROBE_TOP_P="${PROBE_TOP_P:-0.95}"
PROBE_TOP_K="${PROBE_TOP_K:-20}"
PROBE_MAX_NEW_TOKENS="${PROBE_MAX_NEW_TOKENS:-1024}"

MAX_STEPS="${MAX_STEPS:-100}"
SAVE_STEPS="${SAVE_STEPS:-50}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-1024}"
LR="${LR:-2e-6}"
DATASET_LIMIT="${DATASET_LIMIT:-}"

RUN_PROBE="${RUN_PROBE:-1}"
RUN_FILTER="${RUN_FILTER:-1}"
RUN_OPD="${RUN_OPD:-1}"
RUN_EVALPLUS="${RUN_EVALPLUS:-1}"
RUN_LIVECODEBENCH="${RUN_LIVECODEBENCH:-1}"
REBUILD_METRICS="${REBUILD_METRICS:-0}"
REBUILD_FILTERED_DATA="${REBUILD_FILTERED_DATA:-0}"
REBUILD_MERGED_LCB_MODEL="${REBUILD_MERGED_LCB_MODEL:-0}"

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  if conda env list | awk '{print $1}' | grep -qx "$TRAIN_ENV"; then
    conda activate "$TRAIN_ENV"
  fi
fi

mkdir -p "$WORK_DIR" "$OPD_OUT_DIR" "$EVALPLUS_OUT_ROOT" "$LCB_LOG_ROOT"

echo "Filtered OPD -> 100-step -> EvalPlus + LiveCodeBench launch"
echo "  WORK_DIR=$WORK_DIR"
echo "  RAW_TRAIN=$RAW_TRAIN"
echo "  RAW_VAL=$RAW_VAL"
echo "  OPD_MODEL_DIR=$OPD_MODEL_DIR"
echo "  MAX_STEPS=$MAX_STEPS"
echo "  GPU_IDS=$GPU_IDS"

if [[ "$RUN_PROBE" == "1" ]]; then
  if [[ "$REBUILD_METRICS" == "1" || ! -s "$METRICS_JSONL" ]]; then
    echo "[1/5] Probing teacher-aligned metrics"
    CUDA_VISIBLE_DEVICES="$GPU_IDS" "$PYTHON_BIN" "$OPSD_ROOT/scripts/probe_teacher_aligned_metrics.py" \
      --input "$RAW_TRAIN" \
      --output "$METRICS_JSONL" \
      --student-model "$BASE_MODEL" \
      --teacher-model "$TEACHER_MODEL" \
      --student-device cuda:0 \
      --teacher-device cuda:1 \
      --opd-top-k "$OPD_TOP_K" \
      --opd-topk-strategy "$OPD_TOPK_STRATEGY" \
      --opd-topk-weight-mode "$OPD_TOPK_WEIGHT_MODE" \
      --opd-teacher-temperature 1.0 \
      --temperature "$PROBE_TEMPERATURE" \
      --top-p "$PROBE_TOP_P" \
      --top-k "$PROBE_TOP_K" \
      --max-new-tokens "$PROBE_MAX_NEW_TOKENS" \
      --report "$METRICS_REPORT"
  else
    echo "[1/5] Reusing metrics JSONL: $METRICS_JSONL"
  fi
fi

if [[ "$RUN_FILTER" == "1" ]]; then
  if [[ "$REBUILD_FILTERED_DATA" == "1" || ! -s "$SELECTED_TRAIN" ]]; then
    echo "[2/5] Selecting teacher-aligned prompts"
    "$PYTHON_BIN" "$OPSD_ROOT/scripts/select_teacher_aligned_prompts.py" \
      --input "$RAW_TRAIN" \
      --metrics-jsonl "$METRICS_JSONL" \
      --output "$SELECTED_TRAIN" \
      --report "$SELECTED_REPORT" \
      --min-overlap "$MIN_OVERLAP" \
      --min-teacher-advantage "$MIN_TEACHER_ADVANTAGE" \
      --min-compile-rate "$MIN_COMPILE_RATE" \
      --min-public-or-plus-pass-rate "$MIN_PUBLIC_OR_PLUS_PASS_RATE"
  else
    echo "[2/5] Reusing selected train split: $SELECTED_TRAIN"
  fi

  if [[ "$REBUILD_FILTERED_DATA" == "1" || ! -s "$FILTERED_VAL" ]]; then
    cp "$RAW_VAL" "$FILTERED_VAL"
  fi
  TRAIN_LINES="$(wc -l < "$SELECTED_TRAIN" | tr -d ' ')"
  VAL_LINES="$(wc -l < "$FILTERED_VAL" | tr -d ' ')"
  echo "  selected train lines: $TRAIN_LINES"
  echo "  val lines: $VAL_LINES"
else
  TRAIN_LINES="$(wc -l < "$RAW_TRAIN" | tr -d ' ')"
  VAL_LINES="$(wc -l < "$RAW_VAL" | tr -d ' ')"
  SELECTED_TRAIN="$RAW_TRAIN"
  FILTERED_VAL="$RAW_VAL"
fi

if [[ "$RUN_OPD" == "1" ]]; then
  echo "[3/5] Running 100-step sanitized full-code OPD"
  ALLOW_SHORT_OPD=1 \
  ALLOW_FILTERED_DATASET=1 \
  DATASET_PATH="$SELECTED_TRAIN" \
  VAL_DATASET_PATH="$FILTERED_VAL" \
  DATASET_LIMIT="${DATASET_LIMIT:-$TRAIN_LINES}" \
  OUT_DIR="$OPD_OUT_DIR" \
  RUN_CONFIG="$RUN_CONFIG" \
  MAX_STEPS="$MAX_STEPS" \
  SAVE_STEPS="$SAVE_STEPS" \
  MAX_COMPLETION_LENGTH="$MAX_COMPLETION_LENGTH" \
  LR="$LR" \
  GPU_IDS="$GPU_IDS" \
  CONDA_ENV="$TRAIN_ENV" \
    "$OPSD_ROOT/scripts/run_qwen3coder30b_to_qwen3_8b_sanitized_fullcode_opd.sh"
fi

if [[ ! -d "$OPD_MODEL_DIR" ]]; then
  echo "ERROR: expected OPD model dir does not exist: $OPD_MODEL_DIR" >&2
  exit 2
fi

if [[ "$RUN_EVALPLUS" == "1" ]]; then
  echo "[4/5] Running EvalPlus on the 100-step OPD adapter"
  STAMP="$EVALPLUS_STAMP" \
  CONFIG="$EVALPLUS_CONFIG" \
  MODEL="$OPD_MODEL_DIR" \
  OUT_ROOT="$EVALPLUS_OUT_ROOT" \
  GPU="$GPU0" \
  RUN_MBPP=1 \
  DISABLE_THINKING=1 \
    "$ROOT_DIR/run_direct_code_evalplus.sh"
  echo "EvalPlus summary written under: $EVALPLUS_OUT_ROOT"
fi

if [[ "$RUN_LIVECODEBENCH" == "1" ]]; then
  echo "[5/5] Merging adapter for LiveCodeBench and evaluating"
  if [[ "$REBUILD_MERGED_LCB_MODEL" == "1" || ! -d "$MERGED_LCB_MODEL_DIR" ]]; then
    rm -rf "$MERGED_LCB_MODEL_DIR"
    mkdir -p "$MERGED_LCB_MODEL_DIR"
    "$PYTHON_BIN" - <<PY
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = Path(r"$BASE_MODEL")
adapter = Path(r"$OPD_MODEL_DIR")
out = Path(r"$MERGED_LCB_MODEL_DIR")

tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    base,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
)
model = PeftModel.from_pretrained(model, adapter)
model = model.merge_and_unload()
model.save_pretrained(out, safe_serialization=True, max_shard_size="2GB")
tokenizer.save_pretrained(out)
PY
  fi

  PYTHONPATH="/root/private_data/system_cache/LiveCodeBench${PYTHONPATH:+:$PYTHONPATH}" \
  CUDA_VISIBLE_DEVICES="$GPU0" \
    "$PYTHON_BIN" -m lcb_runner.runner.main \
      --model local/Qwen3-8B-OPD100-PureCode \
      --local_model_path "$MERGED_LCB_MODEL_DIR" \
      --scenario codegeneration \
      --release_version release_v2 \
      --n 1 \
      --temperature 0.0 \
      --top_p 1.0 \
      --max_tokens 2048 \
      --evaluate

  LCB_SRC="/root/private_data/system_cache/LiveCodeBench/output/Qwen3-8B-OPD100-PureCode"
  if [[ -d "$LCB_SRC" ]]; then
    mkdir -p "$LCB_OUT_ROOT"
    cp -f "$LCB_SRC"/Scenario.codegeneration_1_0.0*.json "$LCB_OUT_ROOT"/
    cp -f "$LCB_SRC"/Scenario.codegeneration_1_0.0*.json "$WORK_DIR"/ 2>/dev/null || true
  fi
  echo "LiveCodeBench outputs archived under: $LCB_OUT_ROOT"
fi

echo "Done."
echo "  OPD adapter: $OPD_MODEL_DIR"
echo "  EvalPlus: $EVALPLUS_OUT_ROOT"
echo "  LiveCodeBench: $LCB_OUT_ROOT"
