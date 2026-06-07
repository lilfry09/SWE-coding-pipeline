# Reward Data Iteration Report

## 1. 背景

前一轮实验中，我们已经完成了 strict SFT，并验证数据清洗确实有效：

- 旧 SFT 的 HumanEval+ 为 0.720；
- strict SFT 的 HumanEval+ 提升到 0.750；
- strict SFT 的 MBPP+ 提升到 0.712。

随后我们尝试基于 strict SFT 做 executable-reward GRPO，但 gen2 和 gen8 两轮 GRPO 都没有带来 HumanEval+ 提升：

| 模型 | HumanEval+ | MBPP+ |
|---|---:|---:|
| base | 0.768 | 0.696 |
| strict SFT | 0.750 | 0.712 |
| gen2 GRPO | 0.744 | 0.712 |
| gen8 GRPO | 0.744 | 0.709 |

这说明问题不主要是 `num_generations` 或 batch size，而是 reward 数据本身的泛化性不足。

## 2. 问题定位

上一版 GRPO reward 数据全部来自 EvalPlus MBPP：

- train: 360 条；
- val: 18 条；
- source: `evalplus:mbpp`。

这带来两个问题：

1. **同分布偏置**  
   reward 数据和 MBPP/MBPP+ 评测分布高度重合，因此模型更容易优化 MBPP 风格的小函数题。

2. **泛化不足**  
   HumanEval+ 没有被 reward 直接覆盖，更适合作为泛化指标。GRPO 后 HumanEval+ 没涨，说明 MBPP reward 没有效迁移到 HumanEval+。

结论：继续单纯调 GRPO 参数收益有限，需要换一版外部、去污染、有执行测试的 reward 数据。

## 3. 新 reward 数据设计

新方案使用 APPS + TACO 作为外部 reward 数据来源：

- APPS: 主要取 introductory/interview 难度；
- TACO: 主要取 EASY/MEDIUM 难度；
- 配比目标约为 APPS:TACO = 60:30，实际归一化后约 2:1。

选择原因：

- 两者都包含可执行测试；
- 题目来源不同于 HumanEval/MBPP；
- 任务更丰富，能减少只优化 MBPP 分布的问题。

## 4. 数据过滤策略

为了让数据能接入当前 `ExecutableCodeReward`，我们先只保留函数式任务：

- 必须有 `fn_name`；
- 必须能转成 `entry_point + assert` 格式；
- 必须有足够测试；
- 过滤 stdin/stdout、interactive、测试过少的任务；
- 过滤与 EvalPlus entry point 重合的任务；
- 过滤与 EvalPlus prompt 相似度过高的任务。

生成格式和当前 GRPO 完全兼容：

```json
{
  "task_id": "apps:xxxx",
  "prompt": "...",
  "entry_point": "foo",
  "public_tests": ["assert foo(...) == ..."],
  "plus_tests": ["assert foo(...) == ..."],
  "source": "apps"
}
```

当前已经生成第一版外部候选集：

| 文件 | 条数 |
|---|---:|
| `datasets/code_exec_external_apps_taco_raw.jsonl` | 296 |
| `datasets/code_exec_external_apps_taco_train.jsonl` | 282 |
| `datasets/code_exec_external_apps_taco_val.jsonl` | 14 |

候选集分布：

- APPS: 218；
- TACO: 78；
- public tests 平均 3.0 条；
- plus tests 平均 15.7 条。

## 5. Pass-rate 过滤

仅有外部数据还不够，GRPO 还需要 reward 有方差。太简单的题所有 completion 都过，太难的题所有 completion 都不过，都会导致 advantage 接近 0。

因此增加 pass-rate 过滤：

1. 用 strict SFT 对每道 reward task 采样 8 个 completion；
2. 用 public + plus tests 执行打分；
3. 只保留 `plus_pass_rate` 在 0.2 到 0.8 之间的题。

这一步目标是留下“模型有时会做对、有时会做错”的中等难度任务，让 GRPO 真正有学习信号。

第一版 pass-rate 过滤已经完成，生成：

| 文件 | 用途 |
|---|---|
| `datasets/code_exec_external_apps_taco_passrate_raw.jsonl` | 过滤后的全量 reward 数据 |
| `datasets/code_exec_external_apps_taco_passrate_train.jsonl` | GRPO train |
| `datasets/code_exec_external_apps_taco_passrate_val.jsonl` | GRPO val |
| `datasets/code_exec_external_apps_taco_passrate_report.jsonl` | 每题 pass-rate 统计 |

第一版过滤后保留 84 条 reward 数据，其中 train 80 条、val 4 条。后续为了提升覆盖度，又扩大到 target400 版本：

| 文件 | 条数 |
|---|---:|
| `datasets/code_exec_external_apps_taco_target400_passrate_raw.jsonl` | 421 |
| `datasets/code_exec_external_apps_taco_target400_passrate_train.jsonl` | 400 |
| `datasets/code_exec_external_apps_taco_target400_passrate_val.jsonl` | 21 |

## 6. GRPO 实验设置

过滤完成后，从 strict SFT 继续跑 GRPO：

```text
base Qwen2.5-7B-Instruct
  -> strict SFT
  -> APPS+TACO external reward GRPO
  -> EvalPlus HumanEval+/MBPP+ evaluation
```

第一轮配置：

- 2xA800；
- `num_generations=4`；
- `per_device_train_batch_size=2`；
- 从 strict SFT adapter 继续训练；
- reward 数据使用 pass-rate 过滤后的 APPS+TACO train set。

主要判断指标：

- 主指标：HumanEval+；
- 辅助指标：MBPP+；
- 如果 HumanEval+ 超过 strict SFT 的 0.750，说明外部 reward 数据带来了泛化收益；
- 如果 HumanEval+ 接近或超过 base 的 0.768，则说明 GRPO 方向真正有效。

400 条 behavior-penalty 版本配置：

- 1xA800；
- `num_generations=4`；
- `per_device_train_batch_size=4`；
- `max_steps=100`；
- `learning_rate=2e-7`；
- `beta=0.05`，加强 KL 约束；
- reward 数据使用 target400 APPS+TACO train set；
- 对不符合 EvalPlus 函数语义的行为加轻量 penalty，包括 markdown、解释文字、顶层 assert/print、无要求时的 defensive checks。

## 7. 阶段性表述

在第一版外部 reward 实验前，可以这样总结当时的判断：

> 我们最初用 MBPP/EvalPlus 作为 executable reward 做 GRPO，虽然 reward 链路跑通，gen8 的组内 reward 方差也比 gen2 健康，但 HumanEval+ 没有提升，说明 reward 数据存在同分布偏置。于是我们把 reward 数据从 MBPP 切换到 APPS+TACO 这类外部分布任务，并做了函数式抽取、EvalPlus 去污染、测试数量过滤，以及 strict SFT pass-rate 过滤。这样留下的任务既能执行打分，又能保证 GRPO 有 reward 方差。

## 8. APPS+TACO GRPO 结果复盘

APPS+TACO pass-rate reward GRPO 已经跑通，但 EvalPlus 结果没有超过 strict SFT：

| 模型 | HumanEval+ | MBPP+ |
|---|---:|---:|
| strict SFT | 0.750 | 0.712 |
| APPS+TACO GRPO | 0.738 | 0.701 |

诊断结论：

- reward std/group 是健康的，全程平均 reward std 约 0.577，说明 GRPO 有组内差异信号；
- compile rate 和输出格式是好的，完整 EvalPlus 样本没有 markdown 和编译失败；
- public/base pass 较高，但 plus pass 没涨，说明 reward 更偏向通过基础测试；
- MBPP 失败样例高度集中在 defensive checks，生成样本里大量出现 `assert isinstance` / `raise TypeError` / `raise ValueError`。

因此问题不是“GRPO 完全没学到”，而是学到了一种不适合 EvalPlus 函数语义题的防御式行为。

## 9. Behavior penalty 实验设计

针对第一版 APPS+TACO GRPO 的失败现象，我们做了一个更保守的 ablation：

1. 对 defensive pattern 加轻量 penalty；
2. 过滤 reward 数据里的输入校验/异常处理型题；
3. 降低 GRPO 更新强度，并保存中间 checkpoint 做 sweep。

新增文件：

| 文件 | 用途 |
|---|---|
| `filter_reward_data_behavior.py` | 从 pass-rate reward 数据里过滤输入校验型任务 |
| `datasets/code_exec_external_apps_taco_behavior_raw.jsonl` | 行为过滤后的 reward 数据，70 条 |
| `datasets/code_exec_external_apps_taco_behavior_train.jsonl` | 新版 GRPO train，67 条 |
| `datasets/code_exec_external_apps_taco_behavior_val.jsonl` | 新版 GRPO val，3 条 |
| `config_code_sft_grpo_apps_taco_behavior_penalty_grpo.yaml` | behavior penalty GRPO 配置 |

新版配置要点：

- 从 strict SFT adapter 继续训练；
- reward 数据从 84 条过滤到 70 条，去掉 14 条 validation/error-handling prompt；
- `learning_rate` 从 `5e-7` 降到 `2e-7`；
- 小规模 ablation 可将 `max_steps` 从 50 降到 30；
- 正式 target400 版本使用 `max_steps=100`；
- `save_steps=20`，保留 checkpoint-40/60/80/100 做 checkpoint-level EvalPlus；
- `beta` 从 0.02 提到 0.05，加强 KL 约束；
- defensive penalty 为每处 `-0.05`，最多 `-0.15`；
- 只有 prompt 没有要求 `raise/exception/invalid/error/TypeError/ValueError` 等异常处理时，才惩罚 defensive checks。

这一版的核心判断：

- 如果 HumanEval+/MBPP+ 回升，说明上一版主要是 defensive behavior drift；
- 如果 public pass 仍高但 plus pass 不涨，说明还需要更强的 reference/differential testing；
- 如果早期 checkpoint 好于 final，说明 GRPO 更新过强，需要 early stopping。

## 10. Target400 + behavior penalty 结果

扩大到 400 条 APPS+TACO reward 数据，并加入 behavior penalty 后，GRPO 终于从负收益变成小幅正收益。

训练信息：

| 项目 | 结果 |
|---|---|
| train/val | 400 / 21 |
| 训练步数 | 100 / 100 |
| 训练用时 | 约 1 小时 20 分钟 |
| final checkpoint | `outputs/grpo_exec/qwen2.5_7b_instruct_direct_code_apps_taco_target400_behavior_penalty_grpo/final` |
| 训练日志 | `system_cache/SWEagent_related/train_grpo/logs/train_grpo_target400_penalty_1xa800_20260505_195729.log` |

训练侧诊断：

| 诊断指标 | 观察 | 结论 |
|---|---|---|
| reward mean | 全程平均 0.5485，最后 10 步平均 0.5517 | reward 没有崩，训练在稳定优化 |
| reward std/group | 全程平均 0.5511 | 组内候选有差异，GRPO 有有效 advantage 信号 |
| frac reward zero std | 全程平均 0.3113 | 仍有约三成 batch 信号较弱，但整体可训练 |
| KL | 全程平均约 0.000316 | 更新幅度较保守，没有明显偏离 strict SFT |

EvalPlus / LiveCodeBench 结果：

| 模型 | HumanEval | HumanEval+ | MBPP | MBPP+ | LiveCodeBench |
|---|---:|---:|---:|---:|---:|
| strict SFT | 0.805 | 0.750 | 0.833 | 0.712 | 未测 |
| APPS+TACO 84 条 GRPO | 0.793 | 0.738 | 0.817 | 0.701 | 未测 |
| target400 + penalty GRPO | **0.817** | **0.762** | 0.831 | **0.722** | **0.309** |

补充说明：LiveCodeBench 这里采用 `release_v2`、`pass@1`、`n=1` 的纯代码抽取协议评测；同协议下 Qwen2.5 base 为 `0.297`，target400 + penalty GRPO 为 `0.309`，说明这版 GRPO 在 LiveCodeBench 上也有小幅正收益，但提升幅度小于 EvalPlus 上的 HumanEval+/MBPP+。

面试展示用核心表：

| 模型 | HumanEval+ | MBPP+ | LiveCodeBench |
|---|---:|---:|---:|
| Base | 0.768 | 0.696 | 0.297 |
| strict SFT | 0.750 | 0.712 | 未测 |
| APPS+TACO 84 条 GRPO | 0.738 | 0.701 | 未测 |
| target400 + penalty GRPO | **0.762** | **0.722** | **0.309** |

相对 strict SFT：

- HumanEval+ 从 0.750 提升到 0.762，提升 0.012；
- MBPP+ 从 0.712 提升到 0.722，提升 0.010；
- HumanEval base 从 0.805 提升到 0.817；
- MBPP base 从 0.833 到 0.831，基本持平。

诊断结论：

- `compile rate` 和输出格式问题已经基本解决，主要收益不是来自简单格式修复；
- public/base pass 和 plus pass 同时小幅提升，说明这版不是单纯 overfit public tests；
- 84 条 APPS+TACO 版本下降，400 条 + penalty 版本上升，说明 reward 数据覆盖度和行为约束都很关键；
- 当前提升幅度还不大，需要继续做 checkpoint sweep、更多外部任务和更细的错误类型分析。

## 11. 更新后的面试表述

可以这样总结：

> 我们一开始发现 strict SFT 虽然修复了输出格式，但直接用 MBPP 做 executable reward 的 GRPO 没有提升 HumanEval+，说明 reward 数据有同分布偏置。于是我们换成 APPS+TACO 外部数据，并做函数式抽取、EvalPlus 去污染、pass-rate 过滤，保证 reward 可执行且有方差。第一版 84 条外部 reward 仍然下降，错误集中在 defensive checks，说明模型学到了一些不适合 EvalPlus 函数题的防御式行为。最后我们把 reward 数据扩大到 400 条，并加入轻量 behavior penalty，HumanEval+ 从 strict SFT 的 0.750 提升到 0.762，MBPP+ 从 0.712 提升到 0.722，证明 GRPO 在外部 reward 数据和行为约束更合理后可以带来小幅泛化收益。
