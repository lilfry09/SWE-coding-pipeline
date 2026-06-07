# Qwen3 OPD 全量复盘

## 一句话结论

我把 Qwen3-Coder-30B -> Qwen3-8B 的 OPD 从 smoke、top-k probe、sanitized full-code 主线，一路跑到最新的 teacher-aligned clean eval3。结论是：OPD 能稳定改变分布，但还没有把 HumanEval+ 拉回并稳定压过 base；它更像局部分布对齐，不是完整能力迁移。

## 1. 实验谱系

| 阶段 | Run | 关键设置 | 结果 | 结论 |
| --- | --- | --- | --- | --- |
| 早期 smoke | `opsd_qwen3coder_5step.log` | Qwen2.5-7B student, 30B teacher, `max_completion_length=32` | 失败 | 先暴露短 completion / 路径配置问题。 |
| 早期 smoke | `opsd_qwen3_8b_5step_retry.log` | Qwen3-8B student, 30B teacher, 5 step, `max_completion_length=32` | 成功，`train_loss=-0.2282` | 证明 teacher/student scoring 与 LoRA 更新闭环能跑通。 |
| 早期 smoke | `opsd_qwen3_8b_train50_sync.log` | 50 step, `max_completion_length=64` | 成功，`train_loss=-0.2442` | 仍是工程验证，不足以说明能力提升。 |
| sampled OPD 主线 | `qwen3_8b_code_opsd_target400_100step_20260509_030751` | target400, no-think, 100 step | `0.860 / 0.805 / 0.825 / 0.709` | MBPP+ 小涨，HumanEval+ 只是持平。 |
| sampled OPD 加长 | `qwen3_8b_code_opsd_target400_100step_tok1024_20260511_101525` | tok1024, 100 step | `0.854 / 0.793 / 0.817 / 0.701` | HumanEval+ 开始掉，top-level asserts 明显增多。 |
| sanitized full-code 主线 | `sanitized_fullcode_apps_taco_target400_400step_tok1024_lr2e6` | 400 step, sanitized full code | `0.848 / 0.787 / 0.820 / 0.714 / 0.468` | MBPP+ 和 LCB 小涨，但 HumanEval+ 掉到 base 以下。 |
| top-k probe | `topk_opd_thunlp_onlystu_k16_50step_tok1024_20260514_154157` | `only_stu + student_p` | 无正式 benchmark | overlap 约 0.59，advantage 持续为负，主要是局部重排。 |
| top-k 主跑 | `topk_opd_thunlp_onlystu_k16_400step_tok1024_20260514_163436` | `only_stu + student_p`, 400 step | 无正式 benchmark | 训练信号仍偏弱，`opd_topk_advantage_mean` 末期仍为负。 |
| teacher-aligned clean eval3 | `opd100_clean_eval3_20260515_053559` | teacher-aligned filter + 100 step + sanitized full code | `0.854 / 0.799 / 0.815 / 0.701` | 仍是分布 tradeoff，HumanEval+ 没有超过 base。 |

## 2. 各阶段说明

### 2.1 Smoke 阶段

这几次主要是为了把链路打通，不是看分数。

- `opsd_qwen3coder_5step.log` 失败，说明最早的 Qwen2.5 smoke 版本在短 completion 配置上不稳。
- `opsd_qwen3_8b_5step_retry.log` 成功，5 步跑通，最终 `train_loss=-0.2282`。
- `opsd_qwen3_8b_train50_sync.log` 成功，50 步跑通，`train_loss=-0.2442`。

这一步的价值是确认：

1. student sampling 可以跑；
2. teacher scoring 可以跑；
3. LoRA update 可以接上；
4. 后续的 100/400 step 才有资格谈 benchmark。

### 2.2 sampled-token OPD 主线

第一条真正可比较的 OPD 主线是 100-step target400 no-think。

它的表现是：

- HumanEval+ 维持在 `0.805`
- MBPP+ 升到 `0.709`
- 说明 OPD 的收益先出现在 MBPP 风格短题上

但再往后加长到 tok1024 combined 版本，HumanEval+ 直接掉到 `0.793`，MBPP+ 也只剩 `0.701`。这说明更长的训练不是答案，问题不在“步数不够”，而在信号方向本身。

### 2.3 sanitized full-code 400-step 主线

这条线是我第一次把输出严格清成纯代码，再接 OPD 的主线。

结果：

- HumanEval+ 从 base 的 `0.805` 掉到 `0.787`
- MBPP+ 从 `0.696` 升到 `0.714`
- LiveCodeBench 从 `0.454` 升到 `0.468`

这说明它不是完全没学到，而是学到了更偏 MBPP / Codewars 风格的局部模板，包括：

- 更多 visible test / demo assert 风格
- 更多防御式写法
- HumanEval+ 所需的 edge-case 泛化没有跟上

### 2.4 top-k OPD v2

这条线的核心问题是：`only_stu + student_p` 只能重排 student 已经会出的 token，teacher-only token 很难真正进来。

训练里最关键的信号是：

- overlap 大约 `0.59~0.60`
- `opd_topk_advantage_mean` 长期是负的
- teacher entropy 和 student entropy 很接近
- raw rollout 很多都带 markdown，但 sanitize 会把它们改成纯代码后再进 loss

所以它更像“局部分布 reweight”，不是“把 teacher 更优解显式灌给 student”。

### 2.5 teacher-aligned clean eval3

这是最新一轮，也算最“认真”的一轮。

过滤前后是：

- 原始 train `400`
- teacher-aligned 后 `334`
- val `21`

过滤阈值：

- `min_overlap=0.15`
- `min_teacher_advantage=0.0`
- `min_compile_rate=0.01`
- `min_public_or_plus_pass_rate=0.125`

但它最后还是没有把 HumanEval+ 拉回 base 之上：

- HumanEval `0.854`
- HumanEval+ `0.799`
- MBPP `0.815`
- MBPP+ `0.701`

而且 LiveCodeBench 这次没法出分，原因是评测脚本缺：

`lcb_runner/prompts/few_shot_examples/generation/func.json`

这说明最新版本把数据清洗和 teacher-aligned 过滤做得更严了，但还不够改变结论。

## 3. 关键诊断

### 3.1 不是“没训”，而是“训偏了”

训练信号看起来是活的：

- `mean_overlap = 0.5764`
- `mean_advantage = 1.1237`
- `mean_compile_rate = 0.9975`
- `mean_plus_pass_rate = 0.7342`

但更细看：

- `mean_teacher_only_mass = 0.0112`
- `mean_student_only_mass = 0.0025`

这意味着 teacher-only 的有效质量非常少。OPD 在很多样本里不是在引入新的解法，而是在 student 原本分布上做局部重排。

### 3.2 sanitize 是双刃剑

sanitize 让 EvalPlus 抽取更稳定，但也会把 raw rollout 改成另一条轨迹。

在这几轮里，它的副作用很明显：

- 很多 batch 会出现 `All sanitized code trajectories were invalid`
- `sanitize_keep_ratio` 经常只有 `0.25~0.5`
- 训练 loss 看到的已经不是纯 on-policy prefix

所以这里的 OPD 严格说已经不是干净的 on-policy OPD，而是“student rollout + 后处理后的半 off-policy code trajectory”。

### 3.3 数据偏容易

`teacher_aligned` 过滤后的 334 条里，仍然以 APPS/TACO 的 easy / introductory 为主。它对 MBPP/LCB 风格更友好，但对 HumanEval+ 的泛化不够强。

这也是为什么你会看到：

- MBPP+ 偶尔涨
- HumanEval+ 不稳，甚至回落

### 3.4 LiveCodeBench 的问题是工程，不是模型

这次没出分的直接原因是路径缺文件，不是模型失败：

- 缺 `func.json`

所以 LCB 这轮只能写成“未完成评测”，不能写成“分数为 0”。

## 4. 总结判断

OPD 这条线的总体判断是：

1. 链路已经跑通，teacher/student/scoring/LoRA 都没问题。
2. OPD 确实会把模型往一个新的分布推。
3. 这个分布更偏 MBPP / 模板化 / 防御式风格。
4. 但它没有稳定把 HumanEval+ 拉到 base 之上。

所以它现在最准确的表述是：

> OPD 带来了可复查的局部分布收益，但还没有形成稳定的全局能力提升。

## 5. 如果继续做，下一步该怎么改

最有价值的下一步不是继续单纯加步数，而是：

- 把 top-k 策略改成 `union + teacher_p` 或 `intersection`
- 把 sanitize 从“重写轨迹”改成“只 drop / 只记录”
- 真做 teacher-aligned prompt selection，而不是只做 prompt-level copy
- 用 HumanEval+ 做硬 guardrail，别只看 MBPP+

## 6. 可直接讲给面试官的话

> 我完整做了几轮 Qwen3 teacher -> Qwen3-8B student 的 OPD，从 smoke、top-k probe、sanitized full-code 主线，到最新的 teacher-aligned clean eval3。结论不是“OPD 失败”，而是“OPD 能改变分布，但现在的信号更偏局部风格迁移，没把 HumanEval+ 稳定推过 base”。最有价值的发现是：teacher-only token mass 太小、sanitize 会改写 on-policy 轨迹、而 teacher-aligned 数据筛选还不够强，所以它现在更像局部分布对齐，而不是完整的能力迁移。

