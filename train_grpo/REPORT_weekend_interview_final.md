# 代码模型后训练实验面试报告

Last updated: 2026-05-14

## 0. 30 秒总结

我做的是一个代码模型后训练实验：目标不是单纯让模型输出格式更像代码，而是提升可执行代码的真实通过率。

整体路线经历了三步：

1. 先做 strict SFT，把训练目标清洗成纯代码，解决 markdown、解释文字、抽取失败等协议问题。
2. 再做 executable-reward GRPO，用 APPS + TACO 外部代码题和 public/plus tests 做 reward，发现第一版会学到 defensive shortcut。
3. 最后加入 target400 reward 数据和 behavior penalty，让 GRPO 从负收益变成小幅正收益；同时补做了 Qwen3-8B OPD 实验，验证 OPD 在当前设置下更像局部分布对齐，没有稳定超过 base。

最重要的结论：

- SFT 主要解决输出协议和格式，但可能收窄 base 原有能力。
- GRPO 是否有效，关键不只是参数，而是 reward 数据覆盖度、reward 方差和行为约束。
- OPD 不是“强 teacher 一定能带飞 student”，它依赖 teacher-student thinking pattern overlap。当前实验中 OPD 对 MBPP+/LiveCodeBench 有小幅收益，但 HumanEval+ 下降，所以不能宣称整体能力提升。

## 1. 项目背景和转向

最开始尝试的是更接近 SWE-agent / PR coding 的路线，但遇到两个工程限制：

- Docker 环境不可用，完整 repo-level patch 执行链路不好稳定复现；
- PR 数据抓取和清洗太慢，很难在面试前形成可解释、可复查的闭环。

所以我把目标收窄成 direct-code post-training：

```text
Base model
  -> strict pure-code SFT
  -> executable reward GRPO
  -> EvalPlus / LiveCodeBench 评测
  -> 失败类型和 reward 数据复盘
```

这个收窄的好处是：

- 每个样本都可以执行测试；
- reward 和评测都可复查；
- 可以做 HumanEval+、MBPP+、LiveCodeBench 这种标准 benchmark；
- 更适合在短周期内形成完整实验故事。

## 2. SFT 阶段：先修输出协议

### 问题

早期 SFT 数据里有大量 markdown、解释文字、demo assert、顶层执行代码。EvalPlus 评测要求模型返回可抽取、可执行的函数代码。如果 SFT 目标不干净，模型即使会解题，也可能因为输出协议失败。

### 解决

我把 SFT 目标清洗成 strict pure-code：

- 去掉 markdown code fence；
- 去掉自然语言解释；
- 去掉顶层 demo execution；
- 限制不必要外部依赖；
- 保证目标代码可编译；
- 尽量匹配 EvalPlus 的函数式评测协议。

SFT 数据来源：

| 数据 | 数量 |
|---|---:|
| Magicoder OSS Instruct Python raw | 约 20k |
| strict SFT train | 6948 |
| strict SFT val | 365 |

### 结果

strict SFT 相比旧 SFT 明显改善了纯代码输出质量，HumanEval+ 从旧 SFT 的 `0.720` 提升到 `0.750`，MBPP+ 提升到 `0.712`。

但 strict SFT 也有副作用：相对 base，HumanEval+ 没有超过 base，说明它主要做了 format/protocol alignment，也可能把 base 的通用代码能力 mode 拉窄。

## 3. GRPO 阶段一：MBPP reward 不够泛化

一开始用 EvalPlus MBPP 构造 executable reward 数据：

| 模型 | HumanEval+ | MBPP+ |
|---|---:|---:|
| Base | 0.768 | 0.696 |
| strict SFT | 0.750 | 0.712 |
| gen2 GRPO | 0.744 | 0.712 |
| gen8 GRPO | 0.744 | 0.709 |

结论：

- `num_generations` 从 2 到 8 没解决问题；
- MBPP reward 和 MBPP 评测同分布，泛化到 HumanEval+ 不够；
- 问题不主要是 batch size 或采样数量，而是 reward 数据分布和 reward 语义。

## 4. GRPO 阶段二：APPS + TACO 外部 reward

### 数据设计

我换成 APPS + TACO 外部代码题，目标是减少 EvalPlus 同分布偏置。

过滤规则：

- 只保留函数式任务；
- 必须有 entry point；
- 必须有可执行 public tests 和 plus tests；
- 过滤 stdin/stdout、interactive、测试过少任务；
- 做 EvalPlus entry point / task id 级别去污染；
- 用 strict SFT 采样估计 pass-rate，保留 reward 有方差的题。

target400 数据：

| 项目 | 数量 |
|---|---:|
| train | 400 |
| val | 21 |
| APPS | 189 |
| TACO | 211 |
| 平均 public tests | 3.0 |
| 平均 plus tests | 8.8 |

难度分布：

| 难度 | 数量 |
|---|---:|
| easy | 210 |
| introductory | 187 |
| interview | 2 |
| medium | 1 |

### 第一版失败

APPS+TACO 84 条 reward GRPO 跑通后，分数下降：

| 模型 | HumanEval+ | MBPP+ |
|---|---:|---:|
| strict SFT | 0.750 | 0.712 |
| APPS+TACO 84 条 GRPO | 0.738 | 0.701 |

我检查失败样例发现，问题不是 compile 或 markdown，而是行为漂移：

- public pass 但 plus fail；
- defensive checks 增加；
- 模型倾向 `assert isinstance`、`raise TypeError`、`raise ValueError` 这类 shortcut。

这说明 reward 能优化，但没有区分“真正语义正确”和“对 visible tests 友好”。

## 5. GRPO 阶段三：target400 + behavior penalty

针对第一版失败，我做了三件事：

1. reward 数据从 84 条扩大到 target400；
2. 去掉明显输入校验/异常处理型任务；
3. 加轻量 behavior penalty，惩罚不必要的 markdown、解释文字、顶层 assert/print、defensive checks。

训练配置要点：

| 项目 | 设置 |
|---|---|
| base | Qwen2.5-7B-Instruct |
| 起点 | strict SFT adapter |
| reward data | APPS+TACO target400 |
| num_generations | 4 |
| max_steps | 100 |
| learning_rate | 2e-7 |
| beta | 0.05 |
| 训练时长 | 约 1 小时 20 分钟 |

训练诊断：

| 指标 | 观察 | 结论 |
|---|---|---|
| reward mean | 全程平均 0.5485 | reward 没崩 |
| reward std/group | 全程平均 0.5511 | GRPO 有有效组内差异 |
| frac reward zero std | 约 0.3113 | 仍有三成 batch 信号弱 |
| KL | 约 0.000316 | 更新保守，没有明显跑飞 |

最终结果：

| 模型 | HumanEval | HumanEval+ | MBPP | MBPP+ | LiveCodeBench |
|---|---:|---:|---:|---:|---:|
| strict SFT | 0.805 | 0.750 | 0.833 | 0.712 | 未测 |
| APPS+TACO 84 条 GRPO | 0.793 | 0.738 | 0.817 | 0.701 | 未测 |
| target400 + penalty GRPO | 0.817 | 0.762 | 0.831 | 0.722 | 0.309 |

和 strict SFT 相比：

- HumanEval+：`0.750 -> 0.762`
- MBPP+：`0.712 -> 0.722`
- LiveCodeBench：同协议下 Qwen2.5 base 是 `0.297`，target400 + penalty GRPO 是 `0.309`

我的解释：

这不是大幅提升，但它说明 reward 数据覆盖度和行为约束修正后，GRPO 可以从负收益变成小幅正收益。这个结果比“盲目调参数”更有价值，因为它证明了问题定位和数据迭代方向是有效的。

## 6. 错误类型复盘

我没有只看最终分数，还抽样看了失败类型。

50 个失败样例统计：

| 阶段 | over-defensive check | public pass but plus fail | wrong algorithm | syntax/format/timeout |
|---|---:|---:|---:|---:|
| strict SFT | 36 | 12 | 2 | 0 |
| 早期 APPS+TACO GRPO | 38 | 12 | 0 | 0 |
| target400 + penalty GRPO | 35 | 13 | 2 | 0 |

全量失败集合：

| 阶段 | 失败任务数 | over-defensive | public-plus gap | wrong algorithm |
|---|---:|---:|---:|---:|
| strict SFT | 150 | 91 | 55 | 4 |
| 早期 APPS+TACO GRPO | 156 | 100 | 53 | 3 |
| target400 + penalty GRPO | 144 | 90 | 50 | 4 |

结论：

- 主要失败不是格式问题；
- 早期 GRPO 放大了 defensive shortcut；
- behavior penalty 后，总失败数和 defensive failure 都下降。

可以讲的例子：

1. `compare_one`：早期 GRPO 把输入字符串数字转成 float 后直接返回，破坏了原始返回类型契约。
2. `iscube`：早期 GRPO 对负数立方边界处理退化。
3. `filter_integers`：`isinstance(x, int)` 会错误保留 bool，public 过但 plus 挂。

## 7. Qwen3 OPD 实验

我还做了 Qwen3-Coder-30B teacher 到 Qwen3-8B student 的 OPD 实验，目的是验证：

```text
如果先用强 teacher 的 token-level signal 把 student policy mode 抬高，
再接 GRPO，是否比直接从 strict SFT / base 做 GRPO 更好？
```

### 实验设置

| 项目 | 设置 |
|---|---|
| student | Qwen3-8B |
| teacher | Qwen3-Coder-30B-A3B-Instruct |
| 数据 | APPS+TACO target400 |
| 方法 | sampled-token OPD / top-k OPD |
| LoRA | r=32, alpha=64 |
| completion | full-code, max 1024 |
| 评测 | EvalPlus + LiveCodeBench |

### 结果

| 模型 | HumanEval | HumanEval+ | MBPP | MBPP+ | LiveCodeBench |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B Base | 0.866 | 0.805 | 0.812 | 0.696 | 0.454 |
| Qwen3-8B OPD 100-step | 0.860 | 0.805 | 0.825 | 0.709 | 0.452 |
| Qwen3-8B OPD 400-step | 0.848 | 0.787 | 0.820 | 0.714 | 0.468 |

结论：

- MBPP+ 和 LiveCodeBench 有小幅提升；
- HumanEval+ 下降；
- 所以这不是整体能力提升，而是 benchmark distribution tradeoff。

### OPD 为什么没整体涨

我复盘后的判断：

1. `only_stu + student_p` top-k OPD 只能重排 student 已经会生成的 token，无法有效引入 teacher-only 的更优 token。
2. top-k overlap 约 `0.60`，说明师生候选有一定重合，但 `advantage` 没有稳定向 0 收敛，teacher 信号没有被有效吸收。
3. 为了 pure-code，训练时 sanitize 把 raw markdown rollout 改成纯代码，这破坏了严格 on-policy prefix 假设。
4. APPS+TACO target400 主要是 easy/introductory，更容易提升短题和模板化任务，不一定迁移到 HumanEval+。
5. teacher-aligned split 实际还是 `unscored_copy`，没有真正做论文里的 prompt selection。

这可以转化成一个很好的面试观点：

> OPD 不是“强 teacher 一定能把 student 带到 teacher 水平”。它依赖 teacher-student thinking pattern overlap，也依赖 student 当前 rollout 能不能走到 teacher 可利用的状态。我的实验里 OPD 能改变局部分布，但没有稳定迁移 teacher 的完整解题能力。

## 8. LiveCodeBench 是否用于训练

我不建议直接拿当前报分的 LiveCodeBench release_v2 做训练，因为这会污染 benchmark。

更合理的设计是：

- 保留 release_v2 作为 heldout 评测；
- 如果要用 LCB-style 训练，必须按 contest date 或 release version 切分；
- 用旧 release / 非评测 split 做 reward data；
- 用新 release 或 heldout date range 做最终评测。

如果面试官问，可以这样说：

> LiveCodeBench 可以作为下一版 reward 数据来源，但不能直接用正在报分的 release_v2 训练。我会按时间切分或 release 切分，保证 heldout benchmark 不被污染。LCB 更适合做 executable reward / GRPO，而不是简单 SFT，因为它的价值在 hidden tests 和 stdin/stdout 程序正确性。

## 9. 最终可以展示的核心表

### Qwen2.5-7B 后训练主线

| 模型 | HumanEval+ | MBPP+ | LiveCodeBench |
|---|---:|---:|---:|
| Base | 0.768 | 0.696 | 0.297 |
| strict SFT | 0.750 | 0.712 | 未测 |
| APPS+TACO 84 条 GRPO | 0.738 | 0.701 | 未测 |
| target400 + penalty GRPO | 0.762 | 0.722 | 0.309 |

### Qwen3-8B OPD 探索

| 模型 | HumanEval+ | MBPP+ | LiveCodeBench |
|---|---:|---:|---:|
| Qwen3-8B Base | 0.805 | 0.696 | 0.454 |
| Qwen3-8B OPD 100-step | 0.805 | 0.709 | 0.452 |
| Qwen3-8B OPD 400-step | 0.787 | 0.714 | 0.468 |

## 10. 面试讲述版本

可以直接这样讲：

> 我做的是代码模型后训练实验，目标是提升可执行代码的真实通过率。第一步我发现 SFT 数据里有很多 markdown、解释文字和 demo asserts，所以先把 SFT 目标清洗成 strict pure-code，解决了输出协议问题。strict SFT 后 MBPP+ 有提升，但 HumanEval+ 没超过 base，说明 SFT 主要做 format alignment，也可能收窄了 base 的能力 mode。
>
> 第二步我尝试 GRPO。一开始用 MBPP/EvalPlus 同分布 reward，发现 HumanEval+ 没涨，说明 reward 数据泛化不足。于是我换成 APPS+TACO 外部分布，并做函数式抽取、测试覆盖过滤、pass-rate 过滤和污染检查。第一版 84 条外部 reward 仍然下降，我进一步看失败样例，发现模型学到了 defensive checks 和 public-test shortcut。
>
> 第三步我把 reward 数据扩大到 target400，并加 behavior penalty，惩罚不必要的 markdown、解释文字、顶层 assert/print 和 defensive checks。最后 HumanEval+ 从 strict SFT 的 0.750 提升到 0.762，MBPP+ 从 0.712 提升到 0.722，LiveCodeBench 也从 Qwen2.5 base 的 0.297 到 0.309。提升不大，但说明问题不是调参，而是 reward 数据和行为约束设计。
>
> 另外我也做了 Qwen3-Coder-30B 到 Qwen3-8B 的 OPD 实验。OPD 在 MBPP+ 和 LiveCodeBench 有小幅提升，但 HumanEval+ 下降，所以我没有把它包装成成功。我复盘后认为，OPD 依赖 teacher-student thinking pattern overlap；当前 only-student-top-k 策略只能重排 student 已有候选，sanitize 又破坏了严格 on-policy prefix，所以它更像局部分布对齐，而不是完整能力迁移。

## 11. 面试追问速答

### Q1: 为什么 SFT 后 HumanEval+ 反而低于 base？

因为 strict SFT 主要做输出协议对齐，让模型更稳定输出纯函数代码，但也可能把 base 原有的通用代码生成 mode 收窄。这个现象说明 SFT 不等于能力提升，所以我后面用了 GRPO 和 heldout benchmark 验证泛化。

### Q2: 为什么第一版 GRPO 失败？

reward 数据覆盖不足，而且 reward 不能区分真正语义正确和 public-test shortcut。失败样例显示 defensive checks 增多，说明 GRPO 学到了 reward 允许但 EvalPlus 不喜欢的行为。

### Q3: behavior penalty 是不是手工 hack？

它不是为了刷某个 benchmark 的答案，而是为了约束代码函数题的输出契约：不要输出 markdown、解释、顶层 assert/print，不要在题目没要求时加入异常处理。这些都是 direct-code evaluator 的通用协议约束。

### Q4: 为什么 OPD 没成功？

OPD 的关键不是 teacher 强，而是 student on-policy 状态和 teacher token distribution 是否兼容。当前 only-student-top-k 策略看不到 teacher-only 的更优 token，且 sanitize 改写了 rollout，所以 teacher 信号被削弱。结果是 MBPP+/LCB 小涨，但 HumanEval+ 下降。

### Q5: 下一步怎么做？

我会优先做三件事：

1. 对 GRPO：增加更高难度、更接近竞赛题的 reward 数据，并保持 heldout benchmark 不污染。
2. 对 OPD：改成 `union + teacher_p` 或 `intersection` 策略，真正引入 teacher-only token，并修复 sanitize 破坏 on-policy 的问题。
3. 对评测：补副作用评估，比如 IFEval、GSM8K、MultiPL-E 子集，确认代码训练没有明显损害指令遵循、数学推理和多语言能力。

## 12. 不要过度声称的点

面试里要诚实：

- 不要说 GRPO 大幅超过 base，目前只是小幅正收益；
- 不要说 OPD 成功提升整体能力，它只是局部分布收益；
- 不要说完全无污染，只能说做了 exact id / entry point 级别的第一轮污染检查；
- 不要说 reward hacking 是曲线突然 collapse，真实情况是小数据 GRPO 持续保留并放大了 defensive shortcut。

推荐表述：

> 这个项目最有价值的地方不是最终分数有多夸张，而是我完整走了一遍后训练问题定位：从数据清洗、reward 数据构造、失败类型分析，到行为 penalty 和 OPD 机制复盘。每一步都有可执行测试和固定 benchmark 支撑。

