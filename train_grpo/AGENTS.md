# AGENTS.md

## Project Context

This directory contains a focused direct-code post-training pipeline for `Qwen2.5-7B-Instruct`.
The active training goal is to improve complete executable Python/code generation ability through SFT followed by executable-reward GRPO.
The current infra iteration also adds a Qwen3-Coder teacher/baseline path with vLLM rollout, executable scoring, and EvalPlus summaries.

Current scope is direct-code training for general coding correctness. Do not add a patch-format training path unless the user explicitly asks for that separate experiment.

## Current Run Note

Last checked: 2026-05-15 after the OPD100 clean eval3 sweep.

- No tmux training/evaluation job is currently active for this branch.
- Latest completed OPD run:
  - stamp: `opd100_clean_eval3_20260515_053559`
  - work dir: `/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/opd100_clean_eval3_20260515_053559`
  - OPD adapter:
    `/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/opd100_clean_eval3_20260515_053559/opd100/sanitized_fullcode_teacher_aligned_apps_taco_target400_100step_tok1024_lr2e6`
  - EvalPlus root:
    `/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/opd100_clean_eval3_20260515_053559_evalplus`
- Selection details:
  - input: `400`
  - selected teacher-aligned train: `334`
  - val: `21`
  - thresholds:
    - `min_overlap=0.15`
    - `min_teacher_advantage=0.0`
    - `min_compile_rate=0.01`
    - `min_public_or_plus_pass_rate=0.125`
- Latest completed scores for this sweep:
  - HumanEval `0.854`
  - HumanEval+ `0.799`
  - MBPP `0.815`
  - MBPP+ `0.701`
  - LiveCodeBench failed because `lcb_runner/prompts/few_shot_examples/generation/func.json` was missing
- Interpretation:
  - HumanEval/HumanEval+ regressed vs Qwen3-8B base
  - MBPP/MBPP+ improved only slightly
  - treat this as a benchmark distribution tradeoff, not an OPD win
- The old `sanitized_fullcode_opd` / `evalplus_opd` sessions are historical and completed.
- The earlier 100-step and 400-step sanitized full-code OPD runs remain the main reference points for the OPD branch.

## File Map

### Config

- `config_code_sft_grpo.yaml`
  - Main experiment config.
  - Owns model path, system prompt, SFT/GRPO output paths, LoRA settings, training hyperparameters, data paths, generation parameters, and reward settings.
  - Current defaults target `1xA800`: GRPO uses `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, and `num_generations=2`.

- `config_smoke_2xa800.yaml`
  - Temporary smoke-test config.
  - Uses tiny SFT/GRPO step counts and smoke output dirs.
  - Keep it for debugging the pipeline, but do not treat its adapters or metrics as real experiment results.

### Shared Utilities

- `simple_training_utils.py`
  - Shared helpers for config loading, path resolution, JSONL read/write, train/val splitting, message building, and chat-template rendering.
  - Used by nearly every data/training/eval entrypoint.

- `ensure_dependencies.py`
  - Dependency checker/installer for profiles: `sft_code`, `grpo_exec`, `evalplus`, `all`.
  - Use before training to confirm `torch`, `transformers`, `accelerate`, `peft`, `trl`, `datasets`, and `evalplus` are available.

### SFT Data Preparation

- `download_public_code_data.py`
  - Downloads public code-instruction data from Hugging Face datasets.
  - Default source is `ise-uiuc/Magicoder-OSS-Instruct-75K`, filtered to Python rows.
  - Default output is `datasets/magicoder_oss_python_raw.jsonl`.

- `prepare_public_code_data.py`
  - Normalizes public/custom code-instruction JSONL into raw SFT JSONL.
  - Accepts common schemas such as `instruction/input/output`, `prompt/response`, `question/answer`, `problem/solution`, and Magicoder-style rows.
  - Output is usually `datasets/public_code_sft.jsonl`.

- `convert_pr_pipeline_to_sft.py`
  - Converts PR pipeline artifacts into auxiliary SFT samples.
  - Default input is `/root/private_data/SWEagent_related/pr_coding_pipeline/data/processed/scored_kept.jsonl`.
  - Output is usually `datasets/pr_pipeline_sft.jsonl`.
  - These samples are auxiliary SFT data only; they are not used for first-version executable GRPO.

- `mix_sft_sources.py`
  - Mixes normalized public-code SFT rows and PR auxiliary SFT rows.
  - Active default is public-only; `public_ratio=1.0` means PR samples are truly excluded.
  - Output is `datasets/code_sft_raw.jsonl`.

- `prepare_sft_code_data.py`
  - Converts raw SFT rows into TRL chat-style JSONL with `messages=[system,user,assistant]`.
  - Applies strict EvalPlus-like target filtering by default.
  - Performs deterministic train/val split.
  - Outputs `datasets/code_sft_train.jsonl` and `datasets/code_sft_val.jsonl`.

### SFT Training

- `train_sft_code.py`
  - Main SFT training entrypoint.
  - Uses TRL `SFTTrainer` with PEFT LoRA.
  - Reads `datasets/code_sft_train.jsonl` and `datasets/code_sft_val.jsonl`.
  - Saves final adapter to `outputs/sft_code/qwen2.5_7b_instruct_direct_code/final`.

- `run_code_sft_training.sh`
  - Launcher for SFT.
  - Checks dependencies, optionally prepares SFT data, then starts `train_sft_code.py`.
  - Defaults to single-GPU launch; supports multi-GPU launch through `NUM_PROCESSES` and `GPU_IDS`.

### Executable GRPO Data And Reward

- `prepare_exec_grpo_data.py`
  - Builds prompt-only executable GRPO tasks.
  - Can read custom JSONL or derive MBPP-style tasks from EvalPlus.
  - Current prepared outputs are `datasets/code_exec_grpo_train.jsonl` and `datasets/code_exec_grpo_val.jsonl`.
  - HumanEval+ should remain heldout; do not use it for the main training split.

- `code_exec_reward.py`
  - Executable Python reward function for GRPO.
  - Extracts generated code, compiles it, runs public tests and plus tests, and returns scalar rewards.
  - Reward tiers roughly distinguish empty output, compile failure, runtime failure, compile success, public pass, and plus pass.
  - This is a lightweight local executor, not a security sandbox.

- `rollout_vllm.py`
  - Generates reward-task completions through an OpenAI-compatible vLLM server.
  - Default target is Qwen3-Coder-30B-A3B served at `http://127.0.0.1:8010/v1`.
  - Writes rollout JSONL with `task_id`, `prompt`, `completion`, `model`, `sample_index`, and sampling metadata.

- `score_rollouts.py`
  - Scores rollout JSONL files with `ExecutableCodeReward`.
  - Emits scored JSONL plus aggregate diagnostics: `reward_mean`, `reward_std`, `group_reward_std_mean`, `compile_rate`, `public_pass_rate`, `plus_pass_rate`, and error/beh|
                                 avior distributions.

### GRPO Training

- `train_grpo_exec.py`
  - Main executable-reward GRPO training entrypoint.
  - Continues from the SFT adapter when available; can fall back to the base model only if config allows it.
  - Uses `ExecutableCodeReward().score_batch` as the reward function.
  - Validates that global prompt batch size is divisible by `generation.num_generations`.
  - Saves final adapter to `outputs/grpo_exec/qwen2.5_7b_instruct_direct_code/final`.

- `run_exec_grpo_training.sh`
  - Launcher for executable GRPO.
  - Checks dependencies, optionally prepares GRPO data, then starts `train_grpo_exec.py`.
  - Defaults to single-GPU launch; supports multi-GPU launch through `NUM_PROCESSES` and `GPU_IDS`.

### EvalPlus Evaluation

- `direct_code_evalplus.py`
  - Generates direct-code samples for HumanEval+ and MBPP+.
  - Loads either a base model/PEFT adapter path or calls an OpenAI-compatible API with `--api-base`.
  - Writes EvalPlus-compatible sample JSONL plus metadata JSONL.
  - Has tokenizer fallback logic for adapter directories whose tokenizer metadata is incompatible with the current `transformers` version.

- `run_direct_code_evalplus.sh`
  - Launcher for EvalPlus sample generation and official scoring.
  - With `LIMIT` set, it only generates a smoke subset and skips official scoring.
  - Default full outputs go under `/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/<stamp>`.

- `run_qwen3_coder_evalplus.sh`
  - EvalPlus launcher for Qwen3-Coder served by vLLM/OpenAI-compatible API.
  - Uses `direct_code_evalplus.py --api-base` and then `evalplus.evaluate`.

- `summarize_evalplus.py`
  - Parses EvalPlus logs and sample files into `evalplus_summary.json`.
  - Reports pass@1 scores plus compile/markdown/defensive-check/top-level statement quality stats.

- `run_evalplus_checkpoints.sh`
  - Runs EvalPlus over every `checkpoint-*` and `final` directory under a GRPO output root.
  - Intended for checkpoint-level early stopping analysis.

### Full Flow Launcher

- `run_prepare_sft_mix.sh`
  - Convenience launcher for public SFT normalization, PR SFT conversion, and source mixing.
  - Use after `download_public_code_data.py`, or pass `PUBLIC_INPUT=/path/to/data.jsonl` for custom data.

- `run_reward_rollout_vllm.sh`
  - Convenience launcher for vLLM rollout followed by executable scoring.
  - Default input is the APPS+TACO target400 behavior-filter train JSONL.

### Documentation

- `README.md`
  - User-facing quickstart and command reference.
  - Keep this aligned with the actual runnable flow.

- `ROADMAP.md`
  - Scope-control and experiment-planning document.
  - Explains why the current target is direct-code SFT -> executable GRPO rather than full SWE Agent training.
  - Contains the code ability vs agent ability split, SWE migration stages, result-table template, failure-analysis checklist, and Lyna update draft.

- `AGENTS.md`
  - Agent-facing project memory.
  - Keep this updated when defaults, data files, training outputs, or assumptions change.

## Current State

Last updated: 2026-05-15.

### Latest Qwen3 OPD / LiveCodeBench Update

No tmux training/evaluation job is currently running after the latest OPD400 EvalPlus + LiveCodeBench sweep.

Latest completed model:

- Qwen3-8B sanitized full-code OPD 400-step adapter:
  - `/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/sanitized_fullcode_apps_taco_target400_400step_tok1024_lr2e6`
- Training log:
  - `/root/private_data/system_cache/OPSD/opsd_qwen3_8b_400step_20260513_200608.log`
- EvalPlus run dir:
  - `/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/qwen3_8b_opd400_tok1024_lr2e6_evalplus_20260514_030532`
- LiveCodeBench log:
  - `/root/private_data/system_cache/LiveCodeBench/logs/lcb_qwen3_opd400_purecode_after_evalplus_20260514_114933.log`
- LiveCodeBench output:
  - `/root/private_data/system_cache/LiveCodeBench/output/Qwen3-8B-OPD-PureCode/Scenario.codegeneration_1_0.0_eval_all.json`

Current Qwen3 score table, same evaluation protocol as the latest run:

| Model | HumanEval | HumanEval+ | MBPP | MBPP+ | LiveCodeBench |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B Base | `0.866` | `0.805` | `0.812` | `0.696` | `0.454` |
| Qwen3-8B OPD 100-step | `0.860` | `0.805` | `0.825` | `0.709` | `0.452` |
| Qwen3-8B OPD 400-step tok1024 | `0.848` | `0.787` | `0.820` | `0.714` | `0.468` |

Interpretation:

- OPD400 does not show a broad capability gain over Qwen3-8B Base.
- It improves MBPP+ by about `+0.018` and LiveCodeBench by about `+0.014`, but HumanEval+ drops by about `-0.018`.
- Treat this as a benchmark distribution tradeoff, not as an overall OPD win.
- The newer THUNLP-style top-k probe follows the same pattern: overlap is decent (`~0.60`), but `opd_topk_advantage_mean` stays negative throughout training, so the teacher is mostly reweighting the student's local hypotheses instead of injecting a clearly better solution mode.
- In other words, the current OPD signal is informative enough to shift style/distribution, but still too weak to lift HumanEval+ back above base.
- Do not launch a long GRPO continuation from OPD400 by default. The gain is too small and HumanEval+ is already below base.
- If the user still wants a GRPO continuation, run only a short probe first, for example 50 steps, with guardrails:
  - LiveCodeBench should improve by at least `+0.010`.
  - HumanEval+ should not fall below the current OPD400 value `0.787`.
  - Defensive-check / over-defensive behavior should not increase.

### New 400-step OPD probe started

- New training run launched on 2026-05-14:
  - session: `topk_opd400`
  - log: `/root/private_data/system_cache/OPSD/topk_opd_thunlp_onlystu_400step_20260514_163436.log`
  - output dir:
    `/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/topk_opd_thunlp_onlystu_k16_400step_tok1024_20260514_163436`
- Settings:
  - `OPD_TOPK_STRATEGY=only_stu`
  - `OPD_TOPK_WEIGHT_MODE=student_p`
  - `OPD_TEACHER_TEMPERATURE=1.0`
  - `MAX_STEPS=400`
  - `MAX_COMPLETION_LENGTH=1024`
  - `SAVE_STEPS=50`
- The run uses the current sanitized full-code OPD v2 path, not the old 32-token short completion branch.
- Rough wall-clock expectation from the 50-step probe: around 4 hours for the full 400-step run.

Useful interview/PPT wording:

> OPD400 produced a distribution-specific improvement rather than a global improvement: MBPP+ and LiveCodeBench rose slightly, while HumanEval+ dropped below base. Therefore I would not claim OPD solved the initialization problem. I would either stop here and report a distribution tradeoff, or run only a short GRPO probe with HumanEval+ as a generalization guardrail.

### OPD v2 Code State

The paper-inspired OPD v2 implementation has been added in `/root/private_data/OPSD`.

New/changed files:

- `/root/private_data/OPSD/opsd_train.py`
  - Adds `--opd_loss_mode sampled|topk_student`.
  - Adds `--opd_top_k`, default `16`.
  - Adds `--opd_topk_strategy`, default `union` for the current mainline.
  - Strategies now mirror THUNLP/OPD: `only_stu`, `only_tch`, `intersection`, `union`, `union-intersection`.
  - Adds `--opd_topk_weight_mode student_p|teacher_p|none`, default `teacher_p`.
  - Adds `--opd_teacher_temperature`, default `1.0`.
  - Keeps `sampled` as the old baseline path.
- `/root/private_data/OPSD/opsd_trainer.py`
  - Adds `topk_student` external-teacher OPD fast path.
  - Uses configurable top-k candidate sets on each on-policy prefix.
  - Avoids full-vocab log-softmax materialization for the 30B teacher.
  - Logs:
    - `opd_topk_overlap_ratio`
    - `opd_topk_candidate_valid_ratio`
    - `opd_entropy_gap`
    - `opd_overlap_token_advantage`
    - `opd_teacher_entropy_mean`
    - `opd_student_entropy_mean`
    - `opd_topk_advantage_mean`
    - `opd_sampled_advantage_mean` for old sampled mode.
- `/root/private_data/OPSD/scripts/run_qwen3coder30b_to_qwen3_8b_topk_opd.sh`
  - New top-k OPD v2 launcher.
  - Defaults to `topk_opd_apps_taco_target400_union_teacherp_k16_400step_tok1024_lr2e6`.
  - Exposes `OPD_TOPK_STRATEGY`, `OPD_TOPK_WEIGHT_MODE`, and `OPD_TEACHER_TEMPERATURE`.
  - Does not overwrite the old sanitized full-code OPD script.
- `/root/private_data/OPSD/scripts/select_teacher_aligned_prompts.py`
  - New prompt-selection helper.
  - This selects prompts only; it does not create teacher answers and is not verified SFT.
  - Without a metrics JSONL, it writes an `unscored_copy` split so the pipeline is explicit about not having performed teacher-aligned scoring yet.

THUNLP/OPD repo comparison, checked 2026-05-14:

- Reference repo cloned to `/root/private_data/system_cache/OPD_thunlp`.
- Their default OPD launcher is `on_policy_distillation.sh`, based on verl, with:
  - `ADV_ESTIMATOR=token_reward_direct`
  - `LOG_PROB_TOP_K=16`
  - `TOP_K_STRATEGY=only_stu`
  - `REWARD_WEIGHT_MODE=student_p`
  - `TEACHER_TEMPERATURE=1.0`
  - response length default around `7168`, validation response length much larger.
- Important mismatch with our local OPSD implementation:
  - THUNLP treats teacher token distribution as a token-level reward inside a verl on-policy/RL-style trainer.
  - Our OPSD implementation is a TRL/SFTTrainer-style fast distillation loss over on-policy completions.
  - Therefore, matching only `top-k=16` is not a full reproduction of their training dynamics.
- Patch applied after repo comparison:
  - `/root/private_data/OPSD/opsd_train.py` and `/root/private_data/OPSD/opsd_trainer.py` now support the THUNLP top-k strategy family, not only our earlier simplified student-top-k branch.
  - `/root/private_data/OPSD/scripts/run_qwen3coder30b_to_qwen3_8b_topk_opd.sh` now exposes those knobs.
- Verification:
  - `python -m py_compile /root/private_data/OPSD/opsd_train.py /root/private_data/OPSD/opsd_trainer.py`
  - `bash -n /root/private_data/OPSD/scripts/run_qwen3coder30b_to_qwen3_8b_topk_opd.sh`
  - CPU tensor smoke in `pr-coding-pipeline` verified all five strategies return finite loss.

Recommended next OPD probe:

- First run a short strategy ablation, not another blind 400-step run:
  - `OPD_TOPK_STRATEGY=only_stu`
  - `OPD_TOPK_STRATEGY=intersection`
  - optionally `OPD_TOPK_STRATEGY=union`
- Use `ALLOW_SHORT_OPD=1 MAX_STEPS=20 DATASET_LIMIT=40` for mechanism smoke.
- Compare `opd_topk_overlap_ratio`, `opd_overlap_token_advantage`, markdown/compile metrics, then run EvalPlus/LCB smoke only on the best diagnostic candidate.

Validation already run:

- `python -m py_compile OPSD/opsd_train.py OPSD/opsd_trainer.py OPSD/scripts/select_teacher_aligned_prompts.py`
- `bash -n OPSD/scripts/run_qwen3coder30b_to_qwen3_8b_topk_opd.sh`
- 2-step smoke test of `opd_loss_mode=topk_student` completed and logged the new top-k diagnostics.

Top-k OPD v2 command:

```bash
cd /root/private_data/OPSD
CONDA_ENV=pr-coding-pipeline bash scripts/run_qwen3coder30b_to_qwen3_8b_topk_opd.sh
```

Important caveat:

- The current `code_exec_external_apps_taco_target400_teacher_aligned_train.jsonl` is an `unscored_copy` placeholder unless regenerated with a real metrics JSONL.
- For a real paper-inspired teacher-aligned prompt run, first produce per-task metrics with overlap/advantage/compile-rate, then call:

```bash
cd /root/private_data/OPSD
python scripts/select_teacher_aligned_prompts.py \
  --input /root/private_data/SWEagent_related/train_grpo/datasets/code_exec_external_apps_taco_target400_passrate_train.jsonl \
  --metrics-jsonl /path/to/opd_prompt_metrics.jsonl \
  --output /root/private_data/SWEagent_related/train_grpo/datasets/code_exec_external_apps_taco_target400_teacher_aligned_train.jsonl
```

### 2026-05-15 OPD mainline adjustment

- `sanitize` should be treated as a drop-and-log filter, not a rewrite step. If a rollout contains `assert`, `__main__`, or top-level demo prints, drop it from the loss and keep the reason in the metrics.
- Teacher-aligned selection should only use a real metrics JSONL. Do not reuse the old `unscored_copy` dataset for any new run; after real filtering the train file may contain fewer than 400 rows.
- The top-k OPD mainline should default to `union + teacher_p`, not `only_stu + student_p`. The old `only_stu` path is now just an ablation baseline.

### 2026-05-15 OPD clarification

- OPD supervision is still token-level on sampled completions; the `teacher_aligned` dataset is only a prompt-level filter, not teacher token labels.
- The prompt filter exists to keep teacher/student signal usable: teacher advantage, overlap, compile rate, and minimal public-or-plus success are all checked before a prompt is kept.
- The current launcher and code defaults are aligned on `union + teacher_p`; if you call `opsd_train.py` directly, it should follow the same mainline defaults.
- A direct Qwen3-Coder-30B -> Qwen3-8B metrics probe currently needs two visible GPUs. On a one-GPU shell, it should fail early with a clear device check instead of loading half the model stack first.

No training or evaluation job is currently running. Current shell visibility shows two idle A800 GPUs.

### Active Model And Hardware Assumptions

- Qwen2.5 student/base: `/root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct`
- Qwen3 student/base used by the OPSD branch: `/root/private_data/vllm_qwen/models/Qwen3-8B`
- Qwen3-Coder teacher/baseline: `/root/private_data/vllm_qwen/models/Qwen3-Coder-30B-A3B-Instruct`
- Recent OPD runs assume two A800-class GPUs. As of the latest 2026-05-15 check, both GPU 0 and GPU 1 are visible and idle.
- SFT, GRPO, and OPSD experiments are LoRA-based unless explicitly stated otherwise.
- The common LoRA setting is `r=32`, `alpha=64`, `dropout=0.05`, target modules `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`.

### Data State

- Strict direct-code SFT data:
  - Source: Magicoder OSS Instruct Python subset, 20k raw rows.
  - `datasets/code_sft_train.jsonl`: 6948 rows.
  - `datasets/code_sft_val.jsonl`: 365 rows.
  - Targets are strict EvalPlus-like pure code: no markdown fences, no explanation text, no top-level demo execution, no disallowed external imports, no unresolved global dependencies.
- APPS+TACO external reward data:
  - `datasets/code_exec_external_apps_taco_passrate_train.jsonl`: 80 rows (`apps`: 60, `taco`: 20).
  - `datasets/code_exec_external_apps_taco_passrate_val.jsonl`: 4 rows.
  - Larger target400 variants exist under `datasets/code_exec_external_apps_taco_target400_*`.
- EvalPlus400 same-distribution GRPO ablation data:
  - `datasets/code_exec_evalplus_mix_target400_train.jsonl`: 400 rows (`evalplus:mbpp`: 249, `evalplus:humaneval`: 151).
  - `datasets/code_exec_evalplus_mix_target400_val.jsonl`: 21 rows.
  - Treat this as a contaminated same-distribution ablation, not clean held-out generalization.
- Teacher-verified SFT data built from the Qwen3-Coder-30B EvalPlus run:
  - Pure teacher data: 416 verified records before split; train 396, val 20.
  - Source mix: 286 MBPP+, 130 HumanEval+.
  - Strict-mix variant: 416 teacher records + 416 Magicoder strict SFT records; train 791, val 41.
  - Files:
    - `datasets/qwen3_8b_teacher_verified_sft_train.jsonl`
    - `datasets/qwen3_8b_teacher_verified_sft_val.jsonl`
    - `datasets/qwen3_8b_teacher_verified_strict_mix_sft_train.jsonl`
    - `datasets/qwen3_8b_teacher_verified_strict_mix_sft_val.jsonl`

### Main EvalPlus Results

All results below are pass@1 with deterministic direct-code generation unless the run name says otherwise.

| Run | HumanEval+ | MBPP+ | Notes |
| --- | ---: | ---: | --- |
| strict SFT Qwen2.5-7B | `0.750` | `0.712` | Strong stable baseline. |
| early APPS+TACO GRPO | `0.738` | `0.701` | Worse than strict SFT. |
| APPS+TACO target400 + behavior penalty GRPO | `0.762` | `0.722` | Best Qwen2.5 post-training result so far. |
| EvalPlus400 behavior-penalty GRPO | `0.744` | `0.709` | Same-distribution ablation did not beat strict SFT. |
| Qwen3-8B base, no-think vLLM | `0.805` | `0.696` | The no-think setting is required; the think-format run scored 0 because extraction/eval was mismatched. |
| Qwen3-8B OPSD target400 100-step no-think | `0.805` | `0.709` | Improves MBPP+ vs Qwen3-8B base, not HumanEval+. |
| Qwen3-8B OPSD target400 tok1024 combined no-think | `0.793` | `0.701` | Slightly worse than the earlier OPSD run. |
| Qwen3-Coder-30B teacher baseline | `0.866` | `0.791` | Strong teacher on EvalPlus. |

Important quality signal:

- Compile rate is `1.0` for the relevant completed runs.
- Markdown rate is `0` for the relevant completed runs.
- Defensive checks remain common, especially on MBPP-style tasks:
  - strict SFT MBPP: `372/378`
  - APPS+TACO target400 penalty MBPP: `372/378`
  - EvalPlus400 penalty MBPP: `373/378`
  - Qwen3-Coder teacher MBPP: `378/378`
- Because defensive checks also appear heavily in the teacher and strict SFT outputs, the current simple defensive-check regex is a useful warning signal but not by itself a complete explanation of score changes.

### GRPO Reward-Data Findings

- The first APPS+TACO GRPO pass was too small/noisy and underperformed strict SFT.
- Behavior-penalty + target400 APPS+TACO improved over strict SFT:
  - strict SFT: HumanEval+ `0.750`, MBPP+ `0.712`
  - APPS+TACO target400 penalty: HumanEval+ `0.762`, MBPP+ `0.722`
- EvalPlus400 same-distribution ablation did not improve:
  - EvalPlus400 penalty: HumanEval+ `0.744`, MBPP+ `0.709`
- Current interpretation: APPS+TACO external reward data appears more useful than directly training on 400 EvalPlus/MBPP reward tasks, but the effect is small and should be presented as an experimental finding rather than a broad claim.

### OPSD / OPD Branch State

The OPSD repository lives at `/root/private_data/OPSD`. It has local modifications and should be treated as an active experimental fork, not a clean upstream checkout.

Key local changes:

- `opsd_train.py`, `opsd_trainer.py`, and `data_collator.py` are modified.
- New scripts include:
  - `scripts/run_qwen3coder30b_to_qwen25_7b_code_opsd_smoke.sh`
  - `scripts/run_qwen3coder30b_to_qwen3_8b_code_opsd_smoke.sh`
  - `scripts/run_opsd_qwen3_selective.sh`
  - `scripts/run_lifelong_opsd_qwen3_selective.sh`
- External-teacher OPSD is implemented as sampled-token reverse-KL / OPD:
  - student samples tokens;
  - Qwen3-Coder-30B scores the same sampled tokens on GPU1;
  - the student LoRA updates on GPU0;
  - the fast path avoids full-vocab JSD against the 30B teacher.
- Recent stable Qwen3-8B OPSD runs:
  - `/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/qwen3_8b_code_opsd_target400_100step_20260509_030751`
  - `/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/qwen3_8b_code_opsd_target400_100step_tok1024_20260511_101525`
- The OPSD run with `MAX_COMPLETION_LENGTH=1024`, no-think student/teacher, and 100 steps completed successfully.
- Earlier CUDA instability was addressed by removing global `CUDA_LAUNCH_BLOCKING=1`, using synchronized cache clearing, and setting `SAVE_STEPS=50`.

### Known Local Code Modifications

There are many small local changes relative to the original upstream code. Do not assume a clean checkout.

OPSD local changes:

- `data_collator.py`
  - Added schema normalization for local code datasets: `problem`, `prompt`, `question`, `instruction/messages`.
  - Added separate student and teacher prompt builders.
  - Added `teacher_same_as_student`; external-teacher OPD uses the same prompt for student and teacher so the teacher does not see a hidden reference answer.
  - Added Qwen3 `student_thinking` / `teacher_thinking` prompt-template control.
- `opsd_train.py`
  - Loads `GOLDConfig` directly from file to avoid broken/eager vLLM imports from `trl.experimental.gold`.
  - Makes `wandb` optional.
  - Adds local JSONL dataset loading through `--dataset_path` and `--dataset_limit`.
  - Adds direct-code/full-code prompt and sanitize controls for code OPD.
  - Adds external teacher args:
    - `--external_teacher_model_name_or_path`
    - `--external_teacher_device`
    - `--external_teacher_dtype`
  - Adds OPD v2/top-k controls:
    - `--opd_loss_mode sampled|topk_student`
    - `--opd_top_k`
    - `--opd_topk_strategy`
    - `--opd_topk_weight_mode`
    - `--opd_teacher_temperature`
  - Adds selective distillation knobs:
    - entropy gate
    - sentence-PPL gate
    - gate fusion mode
    - importance weighting
  - Adds code-specific guard: `max_completion_length` must be at least 256 for local code OPD.
- `opsd_trainer.py`
  - Adds compatibility fallback for moved TRL imports and optional vLLM imports.
  - Adds `safe_empty_cache()` with CUDA synchronization before cache clearing.
  - Loads an external Qwen3-Coder-30B teacher onto a separate GPU for sampled-token reverse-KL/OPD.
  - Adds sampled-token fast path to avoid full-vocab JSD against the 30B teacher.
  - Adds sanitized full-code path: remove fences / `<think>` / surrounding explanations, keep only compilable Python, and log format/behavior metrics.
  - Treats sanitize as drop-and-log for unsafe/unwanted patterns rather than silently rewriting bad completions into the loss.
  - Adds top-k OPD fast path and diagnostics such as overlap ratio, entropy gap, overlap token advantage, and top-k advantage mean.
  - Adds selective distillation utilities for confidence gates and importance weights.
  - Extends allowed dataset columns to code-style fields (`prompt`, `question`, `instruction`, `input`, `output`).
- New OPSD launch/support files:
  - `accelerate_single_process.yaml`
  - `lifelong_opsd_train.py`
  - `manifests/`
  - `scripts/probe_teacher_aligned_metrics.py`
  - `scripts/run_qwen3coder30b_to_qwen25_7b_code_opsd_smoke.sh`
  - `scripts/run_qwen3coder30b_to_qwen3_8b_code_opsd_smoke.sh`
  - `scripts/run_qwen3coder30b_to_qwen3_8b_sanitized_fullcode_opd.sh`
  - `scripts/run_qwen3coder30b_to_qwen3_8b_topk_opd.sh`
  - `scripts/select_teacher_aligned_prompts.py`
  - `scripts/run_opsd_qwen3_selective.sh`
  - `scripts/run_lifelong_opsd_qwen3_selective.sh`

Hermes-agent local changes:

- `/root/private_data/SWEagent_related/hermes-agent/environments/agentic_opd_env.py`
  - Default OpenAI-compatible server changed to Qwen3-Coder-30B on `http://localhost:8010/v1`.
  - Added `dataset_path`, `dataset_limit`, and `include_hidden_tests_in_prompt`.
  - Added local train_grpo-style code reward JSONL normalization.
  - Separates visible tests from hidden/plus tests; hidden tests are used for reward verification.
  - Added script `scripts/run_qwen3_coder_30b_opd_smoke.sh`.

train_grpo non-git file changes since the original baseline include:

- `train_grpo_exec.py`: resume support, including `--resume-from-checkpoint latest`.
- `train_grpo_exec.py`: OPD adapter + `reward.beta > 0` guard blocks unverified KL-reference runs unless explicitly allowed.
- `prepare_evalplus_mix_grpo_data.py` and `config_code_sft_grpo_evalplus_400_grpo.yaml`: HumanEval/MBPP+ target400 ablation.
- `prepare_teacher_verified_sft_data.py`, `config_qwen3_8b_teacher_verified_sft.yaml`, `config_qwen3_8b_teacher_verified_strict_mix_sft.yaml`, and `run_teacher_verified_sft_experiment.sh`: verified teacher-solution SFT diagnostics.
- `config_qwen3_8b_sanitized_fullcode_opd_grpo_beta0.yaml`, `config_qwen3_8b_sanitized_fullcode_opd_grpo_beta0005.yaml`, and `run_qwen3_8b_sanitized_fullcode_opd_grpo_training.sh`: sanitized full-code OPD -> GRPO continuation path. Use `beta0` as mainline; `beta0005` is guarded.
- `run_qwen3_8b_sanitized_fullcode_opd100_clean_eval3.sh`: one-shot pipeline for teacher-metric probing, teacher-aligned prompt filtering, 100-step sanitized OPD, EvalPlus, and LiveCodeBench. It accepts filtered subsets via `ALLOW_FILTERED_DATASET=1`.
- `run_qwen3_8b_sanitized_fullcode_evalplus_compare.sh`: comparison launcher for Qwen3-8B base / OPD / OPD-GRPO variants.
- `run_qwen3_coder_target400_passrate_rollout_score.sh`: Qwen3-Coder target400 pass-rate rollout and scoring helper.
- `direct_code_evalplus.py` and `run_qwen3_coder_evalplus.sh`: no-think / vLLM / Qwen3-Coder EvalPlus evaluation path.
- `prepare_apps_taco_reward_data.py`, `filter_reward_data_by_pass_rate.py`, `filter_reward_data_behavior.py`, and `code_exec_reward.py`: APPS+TACO reward filtering and behavior-penalty iterations.
- `side_effect_eval.py`: low-cost side-effect benchmark scaffold.
- `REPORT_interview_diagnostics.md` and `REPORT_reward_data_iteration.md`: Chinese interview/report material.

When debugging or reporting, separate three layers:

- experiment result changes;
- data/config changes;
- infrastructure changes needed to make code OPD and 30B external-teacher scoring run at all.

### OPD Failure-Hypothesis Status

Use this as the current interview/diagnostic map.

| Hypothesis | Current status | Evidence so far | Next validation |
| --- | --- | --- | --- |
| A. Teacher/student distribution mismatch | Likely. | Qwen3-Coder is much stronger but has different style and high defensive-check rate. OPSD loss moves, but EvalPlus gains are small/non-monotonic. | Compute token-level NLL/perplexity of teacher solutions under base/strict-SFT/OPSD students and compare distributions. |
| B. Verified completion sample size too small | Mixed. | EvalPlus teacher-verified SFT has 416 records, so B is not true for that dataset. APPS+TACO passrate train has only 80 rows, so B is plausible for the external reward/OPSD setup if that path is used. | Report teacher pass-rate distribution and verified counts on APPS+TACO target400; flag if verified count is under 200 or concentrated in easy buckets. |
| C. Teacher style breaks strict direct-code formatting | Currently weak. | EvalPlus summaries show compile rate `1.0` and markdown `0`; extraction is not the dominant failure for completed no-think runs. | Continue tracking markdown/explanation/top-level print/assert rates for any OPD/SFT variant. |
| D. Wrong KL/reference anchor after OPD -> GRPO | Partly mitigated. | `train_grpo_exec.py` now blocks OPD-initialized GRPO with `reward.beta > 0` unless the unverified KL-reference guard is explicitly bypassed. Mainline OPD -> GRPO should use `beta=0`. | Before any OPD -> GRPO experiment, confirm the OPD adapter path points to a real adapter and keep `MODE=opd_beta0` unless frozen-OPD reference support is implemented. |
| E. Teacher quality too low on reward tasks | Unclear. | Qwen3-Coder-30B is strong on EvalPlus (`0.866` HumanEval+, `0.791` MBPP+), but APPS/TACO pass rate has not been summarized in the same way. | Evaluate/score Qwen3-Coder rollouts on APPS+TACO reward tasks and compare plus-pass/public-pass rates with strict SFT. |

### Reports And Plots

- Interview diagnostics report: `REPORT_interview_diagnostics.md`
- Reward-data iteration report: `REPORT_reward_data_iteration.md`
- OPD full analysis report: `REPORT_opd_complete_analysis.md`
- Training curves:
  - `/root/private_data/system_cache/SWEagent_related/train_grpo/plots/apps_taco_passrate_grpo_curve.svg`
  - `/root/private_data/system_cache/SWEagent_related/train_grpo/plots/evalplus400_grpo_curve_ckpt100.svg`
- EvalPlus summaries are under `/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/*/evalplus_summary.json`.

## Development Rules

- Optimize for general coding correctness, not unified diff formatting.
- Prefer executable tests as the main reward signal.
- Keep HumanEval+ as heldout evaluation unless the user explicitly chooses a training split.
- Do not use HumanEval+ as SFT or GRPO training data for the main experiment.
- MBPP+ is currently used to build executable GRPO tasks; treat HumanEval+ as the stricter heldout metric.
- The current environment has `1xA800`; defaults are LoRA/bf16 and conservative.
- The default GRPO config assumes `num_generations=2` and `grpo.per_device_train_batch_size=2`, so 1-GPU global prompt batch is 2.
- If changing GRPO batch size or GPU count, keep global prompt batch divisible by `generation.num_generations`.
- Use `apply_patch` for edits and keep unrelated files untouched.
- `code_exec_reward.py` is a lightweight local executor, not a security sandbox. Only run trusted benchmark tests/code.
- Qwen3-Coder-30B-A3B is a teacher/baseline and rollout generator for this iteration. Do not LoRA/GRPO-train it unless the user explicitly asks for a separate large-model training experiment.
- For RL infra diagnostics, always track `reward_mean`, `reward_std`, `group_reward_std_mean`, `compile_rate`, `public_pass_rate`, `plus_pass_rate`, and `error_type_distribution`.

## Useful Commands

Syntax check:

```bash
cd /root/private_data/SWEagent_related/train_grpo
python -m py_compile *.py
```

Dependency checks:

```bash
python ensure_dependencies.py --config config_code_sft_grpo.yaml --profile sft_code --check
python ensure_dependencies.py --config config_code_sft_grpo.yaml --profile grpo_exec --check
```

Training flow on a GPU machine:

```bash
cd /root/private_data/SWEagent_related/train_grpo
python download_public_code_data.py --limit 20000
./run_prepare_sft_mix.sh
python prepare_sft_code_data.py --config config_code_sft_grpo.yaml
GPU_IDS=0 PREPARE_DATA=0 ./run_code_sft_training.sh
GPU_IDS=0 PREPARE_DATA=0 ./run_exec_grpo_training.sh
```

Baseline/SFT/GRPO evaluation:

```bash
STAMP=base_full MODEL=/root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct RUN_MBPP=1 GPU=0 ./run_direct_code_evalplus.sh
STAMP=sft_full MODEL=./outputs/sft_code/qwen2.5_7b_instruct_direct_code/final RUN_MBPP=1 GPU=0 ./run_direct_code_evalplus.sh
STAMP=grpo_full MODEL=./outputs/grpo_exec/qwen2.5_7b_instruct_direct_code/final RUN_MBPP=1 GPU=0 ./run_direct_code_evalplus.sh
```

Smoke evaluation:

```bash
LIMIT=5 MODEL=./outputs/grpo_exec/qwen2.5_7b_instruct_direct_code_smoke/final STAMP=grpo_smoke RUN_MBPP=1 GPU=0 ./run_direct_code_evalplus.sh
```

Start Qwen3-Coder-30B-A3B vLLM server:

```bash
/root/private_data/vllm_qwen/scripts/start_qwen3_coder_30b.sh
tail -f /root/private_data/vllm_qwen/logs/qwen3_coder_30b.log
```

Qwen3-Coder EvalPlus smoke/full evaluation:

```bash
LIMIT=5 RUN_MBPP=1 ./run_qwen3_coder_evalplus.sh
RUN_MBPP=1 ./run_qwen3_coder_evalplus.sh
```

Qwen3-Coder reward-task rollout plus executable scoring:

```bash
LIMIT=20 SAMPLES_PER_TASK=2 ./run_reward_rollout_vllm.sh
SAMPLES_PER_TASK=4 ./run_reward_rollout_vllm.sh
```

GRPO checkpoint-level EvalPlus sweep:

```bash
LIMIT=5 MODEL_ROOT=./outputs/grpo_exec/qwen2.5_7b_instruct_direct_code_apps_taco_target400_behavior_penalty_grpo ./run_evalplus_checkpoints.sh
MODEL_ROOT=./outputs/grpo_exec/qwen2.5_7b_instruct_direct_code_apps_taco_target400_behavior_penalty_grpo ./run_evalplus_checkpoints.sh
```

## Data Interfaces

Minimal direct-code SFT JSONL:

```json
{"instruction": "Write a function...", "input": "", "output": "def solve(...): ..."}
```

Minimal executable GRPO JSONL:

```json
{"task_id": "custom_001", "prompt": "Write foo(x).", "entry_point": "foo", "public_tests": ["assert foo(1) == 2"], "plus_tests": ["assert foo(10) == 11"]}
```

## Verification Expectations

For code changes, run the syntax check above at minimum. If reward logic changes, also run a small mock JSONL through `code_exec_reward.py` to verify pass/fail/compile-error behavior.
