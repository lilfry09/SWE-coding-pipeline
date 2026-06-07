# Direct-Code SFT -> Executable GRPO

This directory now contains one active post-training path for `Qwen2.5-7B-Instruct`:

1. prepare direct-code SFT chat data;
2. prepare a strict public-only, EvalPlus-like SFT subset;
3. train a LoRA SFT adapter;
4. prepare executable Python GRPO tasks;
5. continue with GRPO using compile/test reward;
6. evaluate on HumanEval+/MBPP+ with direct code generation.

This project is intentionally scoped to direct-code training for general coding ability.

## Repo Tree

```text
train_grpo/
├── README.md                                      # 本说明：direct-code SFT -> executable GRPO
├── ROADMAP.md                                     # 实验路线、code-vs-agent 能力拆分
├── AGENTS.md                                      # agent/coding 后训练相关长文档和笔记
├── datasets/                                      # 训练、reward、rollout 过滤后的 JSONL 数据
├── outputs/                                       # SFT/GRPO/OPD adapter、checkpoint、run metadata
├── reports*.md / REPORT_*.md                      # 实验复盘、失败分析、面试诊断材料
│
├── config_code_sft_grpo*.yaml                     # Qwen2.5 direct-code SFT/GRPO 主线配置
├── config_qwen3_8b_*opd*.yaml                     # Qwen3-8B OPD / sanitized full-code 实验配置
├── config_qwen3_8b_teacher_verified*.yaml         # verified teacher SFT 实验配置
├── config_smoke_2xa800.yaml                       # 双卡 smoke 配置
│
├── download_public_code_data.py                   # 下载 Magicoder/public code 指令数据
├── prepare_public_code_data.py                    # 统一 public/custom coding 数据格式
├── convert_pr_pipeline_to_sft.py                  # 将 pr_coding_pipeline 产物转成辅助 SFT 数据
├── mix_sft_sources.py                             # 混合 public / PR SFT source
├── prepare_sft_code_data.py                       # strict EvalPlus-like SFT 清洗和 train/val 划分
├── train_sft_code.py                              # TRL SFTTrainer + LoRA 训练入口
│
├── prepare_exec_grpo_data.py                      # 从 custom/EvalPlus 构造 executable GRPO 数据
├── prepare_apps_taco_reward_data.py               # APPS + TACO reward 数据抽取和函数式测试构造
├── prepare_evalplus_mix_grpo_data.py              # EvalPlus mix reward 数据构造
├── filter_reward_data_by_pass_rate.py             # strict SFT 多采样后筛 policy-boundary 题
├── filter_reward_data_behavior.py                 # 过滤 validation/defensive-heavy reward 任务
├── code_exec_reward.py                            # compile/test executable reward + behavior penalty
├── train_grpo_exec.py                             # TRL GRPOTrainer 入口
│
├── rollout_vllm.py                                # OpenAI-compatible rollout 采样
├── score_rollouts.py                              # 用 executable reward 给 rollout 打分
├── prepare_teacher_verified_sft_data.py           # verified teacher completion -> SFT 数据
├── side_effect_eval.py                            # 副作用/不安全行为评估辅助
│
├── direct_code_evalplus.py                        # HumanEval+/MBPP+ direct-code sample 生成
├── summarize_evalplus.py                          # EvalPlus 结果汇总
├── ensure_dependencies.py                         # 按 profile 检查依赖
├── simple_training_utils.py                       # JSONL、配置、split、chat template 通用工具
│
├── run_prepare_sft_mix.sh                         # SFT 数据准备 launcher
├── run_code_sft_training.sh                       # SFT 训练 launcher
├── run_exec_grpo_training.sh                      # GRPO 训练 launcher
├── run_direct_code_evalplus.sh                    # EvalPlus 评测 launcher
├── run_reward_rollout_vllm.sh                     # vLLM rollout + reward scoring
├── run_reward_rollout_sglang.sh                   # SGLang rollout + reward scoring
├── run_teacher_verified_sft_experiment.sh         # verified teacher SFT 实验 launcher
└── run_qwen3_*.sh / run_qwen3_coder_*.sh           # Qwen3/teacher/OPD 相关实验 launcher
```

核心数据流：

```text
Magicoder / public code data
  -> prepare_public_code_data.py
  -> mix_sft_sources.py
  -> prepare_sft_code_data.py
  -> train_sft_code.py
  -> SFT LoRA adapter

APPS + TACO / EvalPlus reward tasks
  -> prepare_apps_taco_reward_data.py / prepare_exec_grpo_data.py
  -> filter_reward_data_by_pass_rate.py
  -> filter_reward_data_behavior.py
  -> train_grpo_exec.py + code_exec_reward.py
  -> GRPO adapter

Base / SFT / GRPO adapter
  -> direct_code_evalplus.py
  -> summarize_evalplus.py
  -> failure analysis reports
```

OPD / teacher 数据流：

```text
student rollout / teacher completion
  -> score_rollouts.py / executable reward verification
  -> prepare_teacher_verified_sft_data.py
  -> Qwen3-8B teacher-verified SFT / OPD-style experiments
  -> EvalPlus / LiveCodeBench comparison
```

面试时可以把这个目录讲成三条线：

- **SFT line**：`download/mix/prepare_sft -> train_sft_code`
- **GRPO line**：`prepare reward data -> pass-rate/behavior filter -> code_exec_reward -> train_grpo_exec`
- **Eval/analysis line**：`direct_code_evalplus -> summarize/report -> bad case analysis`

## Active Files

- `config_code_sft_grpo.yaml` — model, SFT, GRPO, LoRA, reward, and evaluation config.
- `ROADMAP.md` — scope control, experiment plan, code-vs-agent ability split, and weekly deliverables.
- `prepare_sft_code_data.py` — converts common code-instruction JSONL formats into strict pure-code chat JSONL.
- `prepare_public_code_data.py` — normalizes public/custom coding datasets into SFT raw JSONL.
- `convert_pr_pipeline_to_sft.py` — converts `pr_coding_pipeline` artifacts into auxiliary SFT raw JSONL.
- `mix_sft_sources.py` — mixes SFT sources into `datasets/code_sft_raw.jsonl`; the active default is public-only.
- `train_sft_code.py` — TRL `SFTTrainer` + LoRA entrypoint.
- `prepare_exec_grpo_data.py` — creates executable GRPO prompt data from custom JSONL or EvalPlus.
- `code_exec_reward.py` — Python compile/test reward for GRPO.
- `train_grpo_exec.py` — TRL `GRPOTrainer` entrypoint for executable reward training.
- `direct_code_evalplus.py` — direct-code HumanEval+/MBPP+ sample generation.
- `run_code_sft_training.sh` — SFT launcher.
- `run_prepare_sft_mix.sh` — public/PR SFT source preparation and mixing launcher.
- `run_exec_grpo_training.sh` — executable GRPO launcher.
- `run_direct_code_evalplus.sh` — EvalPlus launcher.
- `ensure_dependencies.py` — dependency checker.
- `simple_training_utils.py` — shared JSONL, config, split, and chat-template helpers.

## Data Interfaces

Minimal SFT JSONL:

```json
{"instruction": "Write a function...", "input": "", "output": "def solve(...): ..."}
```

Also accepted:

```json
{"prompt": "Write a function...", "response": "def solve(...): ..."}
{"question": "Write a function...", "answer": "def solve(...): ..."}
```

Minimal executable GRPO JSONL:

```json
{"task_id": "custom_001", "prompt": "Write foo(x).", "entry_point": "foo", "public_tests": ["assert foo(1) == 2"], "plus_tests": ["assert foo(10) == 11"]}
```

Default paths:

```text
datasets/public_code_sft.jsonl
datasets/pr_pipeline_sft.jsonl
datasets/code_sft_raw.jsonl
datasets/code_sft_train.jsonl
datasets/code_sft_val.jsonl
datasets/code_exec_raw.jsonl
datasets/code_exec_grpo_train.jsonl
datasets/code_exec_grpo_val.jsonl
```

The active mixed SFT raw file is public-only. `datasets/code_exec_raw.jsonl` is user-provided unless you prepare GRPO data from EvalPlus.

## Commands

Dependency checks:

```bash
python ensure_dependencies.py --config config_code_sft_grpo.yaml --profile sft_code --check
python ensure_dependencies.py --config config_code_sft_grpo.yaml --profile grpo_exec --check
```

Install only required packages for a profile:

```bash
python ensure_dependencies.py --config config_code_sft_grpo.yaml --profile sft_code --install
```

SFT:

```bash
python download_public_code_data.py --limit 20000
PUBLIC_INPUT=/path/to/public_code_tasks.jsonl ./run_prepare_sft_mix.sh
./run_code_sft_training.sh
```

If you use the default Magicoder Python download path, `PUBLIC_INPUT` can be omitted:

```bash
python download_public_code_data.py --limit 20000
./run_prepare_sft_mix.sh
./run_code_sft_training.sh
```

On a single A800, launch SFT on GPU 0:

```bash
GPU_IDS=0 ./run_code_sft_training.sh
```

Default SFT mixing is public-only. `prepare_sft_code_data.py` then applies a strict EvalPlus-like filter: pure Python code, no markdown fences, no top-level demo execution, no disallowed external imports, and no unresolved global dependencies.

Executable GRPO:

```bash
./run_exec_grpo_training.sh
```

On a single A800:

```bash
GPU_IDS=0 PREPARE_DATA=0 ./run_exec_grpo_training.sh
```

The default GRPO config is set for 1xA800 with `num_generations=2` and global prompt batch size 2.

The SFT and GRPO training launchers prepare train/val files by default. Set `PREPARE_DATA=0` to reuse existing prepared JSONL files.

For a quick GRPO-data smoke test from EvalPlus instead of a custom JSONL:

```bash
python prepare_exec_grpo_data.py --config config_code_sft_grpo.yaml --source evalplus --dataset mbpp --limit 20
```

SGLang rollout smoke test:

```bash
# Terminal 1: start an OpenAI-compatible SGLang policy server.
# SGLang must already be installed in the selected conda environment.
../pr_coding_pipeline/scripts/start_sglang_openai.sh \
  sglang-megatron \
  /root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct \
  Qwen2.5-7B-Instruct \
  8010 \
  127.0.0.1

# Terminal 2: reuse the existing rollout + executable reward scoring path.
API_BASE=http://127.0.0.1:8010/v1 \
SERVED_MODEL_NAME=Qwen2.5-7B-Instruct \
LIMIT=20 \
SAMPLES_PER_TASK=2 \
./run_reward_rollout_sglang.sh
```

`run_reward_rollout_sglang.sh` intentionally reuses `rollout_vllm.py` because both vLLM and SGLang expose OpenAI-compatible chat completion APIs. The generated files are:

```text
rollouts.jsonl
scored_rollouts.jsonl
summary.json
```

Full local EvalPlus task dumps and MBPP executable GRPO data can be prepared with:

```bash
python prepare_exec_grpo_data.py --config config_code_sft_grpo.yaml --source evalplus --dataset mbpp --max-plus-tests 20
```

EvalPlus smoke test:

```bash
LIMIT=5 ./run_direct_code_evalplus.sh
```

Baseline/SFT/GRPO comparison:

```bash
STAMP=base MODEL=/root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct RUN_MBPP=1 ./run_direct_code_evalplus.sh
STAMP=sft MODEL=./outputs/sft_code/qwen2.5_7b_instruct_direct_code/final RUN_MBPP=1 ./run_direct_code_evalplus.sh
STAMP=grpo MODEL=./outputs/grpo_exec/qwen2.5_7b_instruct_direct_code/final RUN_MBPP=1 ./run_direct_code_evalplus.sh
```

## Local Verification

The current machine may not have GPU, `trl`, `peft`, or `evalplus`. These checks still work locally:

```bash
python -m py_compile *.py
python ensure_dependencies.py --config config_code_sft_grpo.yaml --profile grpo_exec --check
```

For reward changes, run a tiny JSONL through:

```bash
python code_exec_reward.py --jsonl /path/to/mock_reward_rows.jsonl
```
