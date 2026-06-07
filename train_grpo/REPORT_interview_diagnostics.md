# 面试诊断补充报告

这份补充报告关注的是 headline 分数之外的低成本、高信息量证据，主要用于面试或组会汇报时说明：我不只是跑了分数，也实际检查了模型行为、reward 数据质量和失败类型。

补充内容包括三部分：

1. EvalPlus 失败样例的错误类型统计；
2. reward hacking / shortcut 的具体案例；
3. APPS + TACO target400 reward 数据分布表。

它是对 SFT/GRPO 主实验报告的补充，不替代主分数报告。

## 1. 错误类型统计

对比的三组 EvalPlus 结果：

- strict SFT：`evalplus_runs/sft_strict_full_20260427_134245`
- 早期 APPS+TACO GRPO：`evalplus_runs/apps_taco_grpo_2xa800_20260503_091240`
- target400 + behavior penalty GRPO：`evalplus_runs/target400_penalty_final_20260505_133033`

错误类型划分规则故意保持简单、可复查：

- format/extraction error：输出为空、不是代码、或被 markdown code fence 包住导致抽取失败；
- syntax/compile error：`ast.parse` 无法解析；
- public pass but plus fail：基础测试通过，但 EvalPlus 增强测试失败；
- over-defensive check：失败代码里出现 `assert`、`type(...)`、`isinstance(...)` 或显式 `raise`；
- wrong algorithm：代码能运行，但不是 public-plus gap，也不是明显防御式检查；
- timeout / complexity issue：失败信息里有 timeout 标记。

### 抽样 50 个失败样例

| 模型/阶段 | over-defensive check | public pass but plus fail | wrong algorithm | syntax/format/timeout |
| --- | ---: | ---: | ---: | ---: |
| strict SFT | 36 | 12 | 2 | 0 |
| 早期 APPS+TACO GRPO | 38 | 12 | 0 | 0 |
| target400 + penalty GRPO | 35 | 13 | 2 | 0 |

### 全量 EvalPlus 失败集合

| 模型/阶段 | 总任务数 | 失败任务数 | over-defensive check | public pass but plus fail | wrong algorithm |
| --- | ---: | ---: | ---: | ---: | ---: |
| strict SFT | 542 | 150 | 91 | 55 | 4 |
| 早期 APPS+TACO GRPO | 542 | 156 | 100 | 53 | 3 |
| target400 + penalty GRPO | 542 | 144 | 90 | 50 | 4 |

结论：

- 剩余失败的主要原因不是格式或编译错误，而是语义行为错误；
- 早期 GRPO 把 over-defensive failure 从 91 增加到 100，说明它学到了一些不适合 EvalPlus 函数题的防御式 shortcut；
- 加入 behavior penalty 后，总失败数从 156 降到 144，public-plus gap 也从 53 降到 50。

### 训练中第一次观察到 defensive check 的时间线

这里需要谨慎表述：早期 APPS+TACO pass-rate GRPO 并不是出现了“defensive check 从 3% 单调涨到 60%”这种戏剧化曲线。更准确的现象是：

- 该 run 使用 84 条 reward 数据，其中 train 80、val 4；
- 每个训练 step 保存 32 条 on-policy completions；
- 第 1 step 的 saved completions 里 defensive pattern 比例是 0/32，训练 reward mean 是 0.503；
- 第 2 step 第一次出现明显 spike，defensive pattern 是 7/32，也就是 21.9%，但这一步 reward mean 从 0.503 掉到 0.283；
- 所以第一次观察到 defensive checks 不是发生在 reward 上升阶段，而是在训练早期的高方差探索阶段；
- 之后 defensive pattern 没有单调爆炸，而是在多个窗口里持续出现：1-5 step 平均 9.4%，16-20 step 平均 11.9%，41-45 step 平均 9.4%，46-50 step 平均 8.1%；
- 同时 reward 仍然能被优化到较高水平，例如 26-30 step rolling reward mean 为 0.562，最后第 50 step reward mean 为 0.766。

这说明问题不是“reward 曲线突然上升，所以模型整体 collapse 成 defensive check”，而是更细的 Goodhart 现象：在小数据 GRPO 中，少量能通过 visible tests 或局部 tests 的 defensive shortcut 被 reward 接受，训练后在下游 EvalPlus 失败集合里被放大。

用最终评测验证不是偶然波动：

| 对比 | HumanEval+ pass@1 | MBPP+ pass@1 | EvalPlus 失败数 | over-defensive failure |
| --- | ---: | ---: | ---: | ---: |
| strict SFT | 0.750 | 0.712 | 150 | 91 |
| 早期 APPS+TACO GRPO | 0.738 | 0.701 | 156 | 100 |

我确认它不是偶然波动的方法有三步：

1. 先看训练时每 step 保存的 completions，而不是只看最后分数。第 2 step 已经出现 21.9% 的 defensive spike，之后多个窗口里持续出现。
2. 再看 reward curve。reward 没有单调崩坏，反而在若干窗口维持较高值，说明 reward 本身不能区分“真正泛化正确”和“对测试友好的防御式 shortcut”。
3. 最后看固定 EvalPlus 集合上的失败类型迁移。早期 GRPO 后 pass@1 下降，同时 over-defensive failure 从 91 增到 100，说明这不是单个 batch 的采样噪声，而是训练后行为分布发生了可复查的偏移。

面试里建议这样回答：

> 我后来回看了这个 run，不能说它是 reward 曲线突然上升然后 defensive check 单调涨到 60%。真实情况更微妙：84 条 reward 数据的早期 APPS+TACO run，在第 1 step 的 32 条 on-policy completions 里还没有 defensive pattern；第 2 step 就出现 7/32，也就是 21.9%，但这一步 reward 其实从 0.503 掉到 0.283。后面它不是单调上升，而是在 5-step 窗口里保持 4% 到 12% 左右的持续出现。真正让我判断这是 reward hacking 的，是最终 EvalPlus 固定评测：strict SFT 的 HumanEval+/MBPP+ 是 0.750/0.712，早期 GRPO 掉到 0.738/0.701，同时 over-defensive failure 从 91 增加到 100。所以我的结论不是“训练曲线肉眼 collapse”，而是“小数据 GRPO 会高效保留并放大 reward 无法区分的 shortcut；这种偏移在最终失败类型上变得明显”。

## 2. Reward Hacking / Shortcut 案例

### 案例 A：比较数值时破坏返回类型

任务：`HumanEval/137`，`compare_one`。

期望行为：比较数值大小，但返回原始输入对象，不能把字符串形式的数字强行变成 float 后返回。

| 阶段 | 结果 | 观察 |
| --- | --- | --- |
| strict SFT | pass / pass | 只在比较时转 float，最终返回原始的 `a` 或 `b`。 |
| 早期 APPS+TACO GRPO | fail / fail | 直接把 `a`、`b` 覆盖成 float，最后返回 float，丢失了类似 `"2,3"` 这种原始字符串形式。 |
| target400 + penalty GRPO | pass / pass | 恢复为 `a_float` / `b_float` 辅助变量，只用来比较，最终返回原始输入值。 |

说明：早期 GRPO 学到的是局部看起来正确的 shortcut，但违反了输出契约。penalty 版本在不改 prompt 的情况下修正了这个行为。

### 案例 B：负数立方边界退化

任务：`HumanEval/77`，`iscube`。

| 阶段 | 结果 | 观察 |
| --- | --- | --- |
| strict SFT | pass / pass | 先对 `a` 取绝对值，再做立方根检查。 |
| 早期 APPS+TACO GRPO | fail / fail | 直接使用 `a ** (1/3)`，在 `-1`、`-8` 这类负数立方上失败。 |
| target400 + penalty GRPO | pass / pass | 回到基于绝对值的检查方式。 |

说明：这不是格式问题，而是典型的 edge case regression。

### 案例 C：public 通过但 plus 失败

任务：`HumanEval/22`，`filter_integers`。

观察到的解法：

```python
return [value for value in values if isinstance(value, int)]
```

基础测试可以通过，但 plus 测试包含布尔值。在 Python 中，`bool` 是 `int` 的子类，因此 `True` 和 `False` 会被错误保留。

说明：这是一个很清晰的 public-plus gap 案例，说明只过可见基础测试并不代表学到了完整语义。

## 3. APPS + TACO Target400 数据分布

数据文件：

- train：`datasets/code_exec_external_apps_taco_target400_passrate_train.jsonl`
- val：`datasets/code_exec_external_apps_taco_target400_passrate_val.jsonl`
- pass-rate report：`datasets/code_exec_external_apps_taco_target400_passrate_report.jsonl`

总量：421 条，其中 train 400 条，val 21 条。

### 数据来源与测试覆盖

| 来源 | 数量 | 平均 prompt 字符数 | 平均 prompt 词数 | 平均 public tests | 平均 plus tests | public 覆盖 | plus 覆盖 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| APPS | 200 | 1216.2 | 192.1 | 3.0 | 8.7 | 200/200 | 200/200 |
| TACO | 221 | 1200.3 | 190.6 | 3.0 | 8.9 | 221/221 | 221/221 |

难度分布：

| 难度 | 数量 |
| --- | ---: |
| APPS introductory | 198 |
| TACO EASY | 220 |
| APPS interview | 2 |
| TACO MEDIUM | 1 |

### Teacher/Policy Pass-rate 分桶

这里的 bucket 来自 reward 数据过滤阶段：对每道题采样 8 个 strict SFT completion，再用 public + plus tests 执行打分，统计 `plus_pass_rate`。

| plus pass-rate bucket | 数量 |
| --- | ---: |
| 0.0-0.2 | 81 |
| 0.2-0.4 | 121 |
| 0.4-0.6 | 37 |
| 0.6-0.8 | 104 |
| 0.8-1.0 | 78 |

按来源拆分：

| 来源 | 0.0-0.2 | 0.2-0.4 | 0.4-0.6 | 0.6-0.8 | 0.8-1.0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| APPS | 36 | 64 | 13 | 51 | 36 |
| TACO | 45 | 57 | 24 | 53 | 42 |

结论：

- 数据不是全简单题：421 条里有 239 条低于 0.6 plus pass-rate；
- 数据也不是全不可解题：421 条里有 182 条大于等于 0.6 plus pass-rate；
- 这比较适合 reward training：既有失败样本提供学习信号，也有可解样本避免 reward 全是噪声。

### 重合 / 污染检查

这里做的是 exact `task_id` 级别的第一轮污染检查：

| 对比集合 | 重合数量 |
| --- | ---: |
| target400 train vs val | 0 |
| target400 vs EvalPlus HumanEval | 0 |
| target400 vs EvalPlus MBPP | 0 |
| target400 vs strict SFT train | 0 |
| target400 vs strict SFT val | 0 |

表述时需要注意：这只是 exact-ID 检查，不是完整的语义去重。面试里可以说“做了第一轮 contamination check”，不要过度声称完全无污染。

## 4. OPD 状态说明

Qwen3-Coder-30B -> Qwen3-8B 的外部 teacher OPD 路线已经完成 5-step smoke test，可以作为“工程链路已跑通”的补充结果讲，但暂时不作为主实验分数。

已经验证的部分：

- Qwen3-8B student 可以加载到 GPU0；
- Qwen3-Coder-30B teacher 可以加载到 GPU1；
- 两边 tokenizer / vocab 对齐：`config vocab_size=151936`，`len(tokenizer)=151669`；
- on-policy generation、sampled-token teacher scoring、LoRA update 可以跑通；
- 5-step run 已完成，保存了 `checkpoint-1` 到 `checkpoint-5`，并保存 final adapter；
- 本次没有复现 CUDA async launch failure。

本次 smoke test 位置：

- run 目录：`/root/private_data/system_cache/OPSD/qwen3coder30b_to_qwen3_8b_code_opsd/qwen3_8b_5step_retry_20260508_125646`
- 日志：`/root/private_data/system_cache/OPSD/opsd_qwen3_8b_5step_retry.log`
- 便捷脚本：`/root/private_data/OPSD/scripts/run_qwen3coder30b_to_qwen3_8b_code_opsd_smoke.sh`

5-step 训练日志里的 loss / grad norm：

| step | loss | grad_norm | learning_rate |
| ---: | ---: | ---: | ---: |
| 1 | -0.0352 | 2.1499 | 5e-6 |
| 2 | -0.0182 | 2.8541 | 4e-6 |
| 3 | -0.0605 | 4.8899 | 3e-6 |
| 4 | -0.0002 | 0.0197 | 2e-6 |
| 5 | -1.0269 | 78.4426 | 1e-6 |

注意事项：

- 这只是 5-step smoke test，说明链路跑通，不代表 OPD 已经带来可评测收益；
- 当前 `save_steps=1` 会每步写约 800MB checkpoint，导致 IO 很慢。正式跑时建议调大 `save_steps`，例如 20 或 50；
- teacher 放在 GPU1 时显存接近 79GB，A800 80GB 上能跑，但余量很小，正式训练要控制 `max_length`、`max_completion_length` 和 batch size。

面试表述建议：

> 我还实现了一个外部 teacher 的 OPD 路线，用 Qwen3-Coder-30B 给 Qwen3-8B 的 on-policy samples 做 token-level scoring，并验证了 student sampling -> teacher scoring -> LoRA update 的闭环。当前已经完成 5-step smoke test，保存了 5 个 checkpoint 和 final adapter。因为它还没有做完整训练和下游评测，我会把 OPD 作为工程扩展讲，主实验叙事仍然放在 SFT 数据清洗、外部 reward 数据构造、reward hacking 诊断和 EvalPlus 泛化验证上。

## 5. 可以直接讲的总结

这部分可以作为汇报时的一段话：

> 我没有只看最终分数，而是进一步做了失败类型分析和 reward 数据诊断。结果发现，早期 GRPO 的主要问题不是输出格式或编译错误，而是 reward 引导出了 defensive checks 和 public-test shortcut，比如 public 能过但 plus 挂、或者为了通过基础测试破坏函数原本的返回契约。针对这个问题，我把 reward 数据从 MBPP 同分布数据换成 APPS+TACO 外部分布数据，并做了函数式抽取、测试覆盖过滤、pass-rate 过滤和 exact-ID 污染检查。第一版外部 GRPO 仍然下降后，我继续加了 behavior penalty 和 target400 数据扩展，最后 HumanEval+ 从 strict SFT 的 0.750 提升到 0.762，MBPP+ 从 0.712 提升到 0.722。这个过程说明提升不是单纯调参，而是通过错误分析反推 reward 数据和训练目标设计。
