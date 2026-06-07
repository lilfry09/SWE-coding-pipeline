# Coding Ability Post-Training Roadmap

## Positioning

The current goal is not to immediately train a full SWE-bench agent. The current goal is to build a minimal, reproducible coding-ability post-training loop:

```text
base model -> SFT -> executable GRPO -> EvalPlus comparison
```

This is intentionally smaller than a full SWE Agent training system. It focuses on direct-code coding ability first, then leaves a clear migration path toward SWE-style agent tasks.

## Why This Scope

Full SWE Agent training mixes too many hard problems at once:

- repo-level issue understanding
- file localization
- patch generation
- Docker/environment reconstruction
- test execution
- trajectory data collection
- SFT and RL
- verifier/reward design

For a short exploration cycle, that scope is too large. The smaller first-stage target is:

- single-file or function-level code tasks
- executable unit-test reward
- LoRA SFT
- GRPO with compile/test feedback
- HumanEval+/MBPP+ evaluation

This still demonstrates the core idea: coding models can be optimized with verifiable feedback.

## Current v0 Pipeline

The current repository implements:

1. Public code SFT data preparation
   - Default source: `ise-uiuc/Magicoder-OSS-Instruct-75K`, Python subset.
   - Prepared data:
     - `datasets/code_sft_train.jsonl`
     - `datasets/code_sft_val.jsonl`

2. Auxiliary PR data conversion
   - Source: `pr_coding_pipeline/data/processed/scored_kept.jsonl`.
   - Used only as SFT auxiliary data.
   - Not used for first-version GRPO.

3. SFT
   - Base model: `/root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct`
   - Method: LoRA bf16 with TRL `SFTTrainer`.
   - Output: `outputs/sft_code/qwen2.5_7b_instruct_direct_code/final`

4. Executable GRPO
   - Data: MBPP-style executable tasks prepared from EvalPlus.
   - Reward: compile/test reward from `code_exec_reward.py`.
   - Output: `outputs/grpo_exec/qwen2.5_7b_instruct_direct_code/final`

5. Evaluation
   - Main heldout metrics:
     - HumanEval+ pass@1
     - MBPP+ pass@1
   - Compare:
     - base
     - SFT
     - SFT -> GRPO

## Code Ability vs Agent Ability

Coding ability and agent ability should be discussed separately.

Coding ability:

- syntax correctness
- function implementation
- algorithmic reasoning
- single-file or short-program generation
- unit-test pass rate

Agent ability:

- repo understanding
- issue localization
- search/read/edit tool use
- patch generation
- test feedback iteration
- multi-step decision making
- trajectory quality

The current pipeline optimizes coding ability. It is a first step toward agent ability, not a replacement for agent training.

## Migration Plan Toward SWE Agent

Stage 1: Direct-code SFT + executable GRPO

- Use public code tasks for SFT.
- Use MBPP-style executable tasks for GRPO.
- Evaluate on HumanEval+/MBPP+.
- Current repo stage: implemented and smoke-tested.

Stage 2: Single-file bug fixing

- Construct tasks with buggy code, issue description, fixed code, and tests.
- Reward:
  - code parses
  - patch applies or edited file compiles
  - public tests pass
  - hidden tests pass

Stage 3: Small-repo patch tasks

- Introduce repo search/read/edit tools.
- Keep environments lightweight.
- Use local unit tests where Docker is not required.
- Analyze localization success separately from patch correctness.

Stage 4: SWE-bench Lite/Verified agent evaluation

- Use Docker-capable machine.
- Focus on evaluation and trajectory collection first.
- Do not start with full RL on SWE-bench.

Stage 5: Agent trajectory SFT and RL

- Train on trajectories:
  - search
  - read
  - edit
  - run tests
  - revise
  - submit patch
- Reward complete trajectories with patch apply, test pass, diff quality, and tool-call validity.

## First Experiment Table

The first real report should contain a table like this:

| Stage | Model Path | HumanEval+ pass@1 | MBPP+ pass@1 | Notes |
|---|---|---:|---:|---|
| Base | `/root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct` | TBD | TBD | no post-training |
| SFT | `outputs/sft_code/qwen2.5_7b_instruct_direct_code/final` | TBD | TBD | Magicoder Python + small PR auxiliary data |
| SFT -> GRPO | `outputs/grpo_exec/qwen2.5_7b_instruct_direct_code/final` | TBD | TBD | executable reward |

Even if GRPO does not improve the metrics, the result is still useful if the analysis is credible.

## Analysis Checklist

If SFT or GRPO does not improve results, check:

- Was SFT data too small or off-distribution?
- Did SFT teach markdown/code-fence habits that hurt direct evaluation?
- Is there benchmark contamination risk?
- Is GRPO reward too sparse?
- Are all candidates in a group receiving the same reward, causing zero advantage?
- Is `num_generations` large enough for useful reward variance?
- Is the reward overfitting visible tests?
- Are generated solutions syntactically valid before EvalPlus sanitization?
- Did GRPO make outputs shorter, longer, or more formatted than expected?

## Optimizer Bias Correction Side Experiment

Keep optimizer bias correction separate from the main coding-ability story.

Suggested framing:

> The main line is coding-ability post-training. Optimizer bias correction is a side experiment about training stability and convergence.

Minimal design:

| Group | Setting |
|---|---|
| baseline | standard AdamW |
| variant | modified bias correction |
| data | same SFT subset |
| model | same small model or Qwen LoRA |
| metrics | train loss, eval loss, gradient norm, HumanEval+/MBPP+ if applicable |

Before implementing, clarify the exact variable:

- Adam bias correction?
- AdamW behavior?
- second-moment estimate?
- warmup-stage bias?
- LoRA-parameter-specific correction?
- small-batch / gradient-accumulation bias?

## Suggested Update To Lyna

```text
老师好，跟您同步一下这两周的进展：
面试后一周我先按您之前建议，把 vLLM 部署跑通了，用 Qwen2.5-7B 简单复现了 MMLU 和 HumanEval 的评测流程。之后我把方向进一步收敛到 LLM coding ability / SWE Agent 这一块，最近看了 Qwen-Seed-Coder 的 technical report、SWE-bench 相关资料，也读了一下 mini-SWE-agent 的源码。

目前我的理解是，代码能力提升可以先从可验证的单文件代码任务入手，跑通 SFT + GRPO 的小闭环；而 SWE Agent 能力更依赖 repo 环境、工具调用、patch 验证和 trajectory 数据。我本来想直接搭“数据收集—清洗—patch 打分—SFT—GRPO”的完整链路，但发现 SWE 环境和 Docker 依赖会比较重，所以这周准备先把范围缩小，在 HumanEval/MBPP 或小型 bug-fix 数据上跑通一个最小 SFT-GRPO pipeline，再逐步迁移到 SWE-bench 风格任务。

另外导师也给了我一个 optimizer bias correction 的小 idea，我准备作为训练稳定性的 side experiment 做一个小 ablation。想请教下您，这样先做一个小规模可验证闭环，再往 SWE Agent 迁移的路线是否合理？
```

## This Week's Concrete Deliverables

1. Run Base/SFT/GRPO evaluation.
2. Fill the result table.
3. Write a short analysis of whether SFT and GRPO helped or hurt.
4. Keep SWE Agent work as roadmap/research, not the immediate training scope.
5. Define optimizer bias correction as a separate, small ablation.
