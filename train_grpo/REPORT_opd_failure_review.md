# OPD 训练未稳定涨分的 Reviewer 诊断

Last updated: 2026-05-14

## 一句话结论

这次 Qwen3-8B OPD 没有稳定超过 base，根因不是单纯训练步数不够，而是 **OPD 信号本身被三件事削弱了**：

1. 当前 top-k 主跑使用 `only_stu + student_p`，只能重排 student 已经会生成的 token，不能有效注入 teacher-only 的更优 token。
2. 训练时 sanitize 把几乎所有 raw rollout 从 markdown 改写成纯代码，破坏了 OPD 的 on-policy prefix 假设，导致 advantage 指标不能完全代表 student 真实访问状态上的 teacher 信号。
3. APPS+TACO target400 数据主要是 easy/introductory，且 teacher-aligned split 目前只是 `unscored_copy`，没有真正筛出 teacher 相对 student 有优势、且 thinking pattern 兼容的 prompt。

因此当前 OPD 更像是“局部分布/格式对齐”，不是“把 30B teacher 的解题能力迁移给 8B student”。

## 关键证据

### 1. 分数是 benchmark tradeoff，不是整体提升

同协议下已有结果：

| 模型 | HumanEval | HumanEval+ | MBPP | MBPP+ | LiveCodeBench |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B Base | 0.866 | 0.805 | 0.812 | 0.696 | 0.454 |
| Qwen3-8B OPD 100-step | 0.860 | 0.805 | 0.825 | 0.709 | 0.452 |
| Qwen3-8B OPD 400-step | 0.848 | 0.787 | 0.820 | 0.714 | 0.468 |

OPD400 相对 base：

- MBPP+ 上升 `+0.018`
- LiveCodeBench 上升 `+0.014`
- HumanEval+ 下降 `-0.018`

这说明训练确实改变了模型分布，但没有形成全局能力提升。

### 2. top-k advantage 不能简单理解为“越正越好”

当前 top-k loss 在 `/root/private_data/OPSD/opsd_trainer.py` 中：

- student top-k / teacher top-k 构造见 `1048-1083`
- 默认 `only_stu` 只使用 student top-k 候选，见 `1085-1088`
- 默认 `student_p` 权重，见 `1114-1116`
- advantage 定义为 `teacher_logp - student_logp`，见 `1135`
- loss 是 `- advantage * student_logp`，见 `1136`

在 `only_stu + student_p` 下，`opd_topk_advantage_mean` 本质上接近 student top-k 条件分布下的 log-ratio，通常会是负数；它更像一个局部 `-KL` 诊断，目标应该是“向 0 收敛”，而不是必须变正。

实际训练日志：

| run | overlap mean | advantage mean | advantage last | entropy gap mean |
|---|---:|---:|---:|---:|
| top-k 50-step | 0.586 | -0.836 | -0.485 | 0.025 |
| top-k 400-step | 0.595 | -0.739 | -0.980 | 0.022 |

解释：

- overlap 约 `0.60`，说明师生 token 候选有中等重合。
- 但 advantage 没有稳定向 0 收敛，400-step 最后反而更负。
- entropy gap 很小，说明 teacher/student 局部不确定性接近，teacher 没有给出明显更清晰的局部方向。

所以不是“训练没动”，而是这个局部 OPD 信号对提升解题能力不够强。

### 3. sanitize 破坏了严格 on-policy 假设

sanitize 逻辑在 `/root/private_data/OPSD/opsd_trainer.py`：

- raw markdown 检测与 fence 抽取：`2010-2030`
- 只要求 compile，通过后记录 top-level assert/print：`2049-2061`
- 将 sanitized completion 重新 tokenize，并替换 generated trajectory：`2127-2178`

关键问题：OPD 理论上应该在 student 自己 rollout 的 prefix 上让 teacher 打分。但这次训练里：

- top-k 400-step raw markdown rate `0.999`
- sanitize changed rate `1.000`
- compile rate `1.000`

也就是说，几乎每条 raw trajectory 都被改写后再进入 loss。典型 raw 形态是：

```text
```python
def ...
```
```

训练实际用的是：

```text
def ...
```

这会导致第一个代码 token 处的 prefix 并不是 student 真实生成的 prefix。严格说，这已经不是纯 on-policy OPD，而是“student rollout + 后处理后的半 off-policy code trajectory”。这会让 advantage/overlap 指标变得不再完全代表 student 自己访问状态上的 teacher 信号。

### 4. 数据分布太容易，且 teacher-aligned selection 没真正生效

当前 APPS+TACO target400 训练集：

| source | count |
|---|---:|
| TACO | 211 |
| APPS | 189 |

难度：

| difficulty | count |
|---|---:|
| easy | 210 |
| introductory | 187 |
| interview | 2 |
| medium | 1 |

平均每题只有约 `3` 个 public tests、`8.8` 个 plus tests。这个数据更容易带来局部模板/格式收益，而不是 HumanEval+ 需要的泛化收益。

另外，`code_exec_external_apps_taco_target400_teacher_aligned_train.jsonl` 当前 metadata 显示：

```json
{"mode": "unscored_copy"}
```

也就是说它没有真正按照 teacher advantage / overlap / compile rate 做筛选。论文里的 teacher-aligned prompt selection 目前还没有落到这次主实验里。

### 5. 模型学到了更多测试/断言风格

EvalPlus 输出质量中，MBPP 的 top-level assert 明显上升：

| 模型 | MBPP top-level assert rate |
|---|---:|
| Base | 0.063 |
| OPD 100-step | 0.053 |
| OPD 400-step | 0.175 |

同时 MBPP defensive rate 本来就很高：

| 模型 | MBPP defensive rate |
|---|---:|
| Base | 0.979 |
| OPD 400-step | 0.992 |

这说明 OPD400 在 MBPP/Codewars 风格上更像“复制 visible tests / demo asserts / 防御式模板”，这能解释 MBPP+ 和 LiveCodeBench 的小幅收益，也能解释 HumanEval+ 没一起涨。

## 根因排序

### P0: 当前 sanitize 方式让 OPD 不再是干净 on-policy

这是最值得先修的工程问题。raw rollout 几乎全带 markdown，但训练 loss 用的是 sanitized code。这样做有利于 EvalPlus 抽取，但会让 teacher/student top-k 诊断偏离真实 student rollout。

### P1: `only_stu + student_p` 策略不能引入 teacher-only 解法

当前默认只在 student top-k 上训练。若 teacher 的更优 token 不在 student top-k 内，模型只会收到“不要太相信当前 token”的负信号，而不会直接看到 teacher 更好的候选。overlap 约 0.60 意味着仍有约 40% teacher top-k 不在 student top-k。

### P2: teacher-aligned 数据没有真正筛选

现在的 teacher-aligned 文件只是原 split 拷贝，缺少论文 recipe 里最关键的 prompt selection。没有先找“teacher 比 student 强、且两者局部分布兼容”的样本，OPD 很容易只做风格扰动。

### P3: 数据太偏 easy/introductory

400 条中 397 条是 easy/introductory。这对 MBPP/LCB 的短题可能有帮助，但对 HumanEval+ 的 edge-case 泛化不足。

### P4: compile-only filter 太弱

sanitize 只要求可编译，不拒绝 top-level asserts、demo main、print 或复制 tests。结果是 MBPP assert 风格明显上升。

### P5: 继续拉长训练不是主解

100-step 到 400-step 没有带来整体提升，HumanEval+ 反而下降。说明瓶颈不是训练不够久，而是训练信号方向不够好。

## 建议的可执行修复路线

### Step 1: 先修诊断口径

新增/改名这些指标：

- `opd_topk_log_ratio_mean`: 取代“advantage mean”这个容易误导的名字。
- `opd_topk_log_ratio_delta_to_zero`: 观察是否向 0 收敛。
- `student_topk_mass_under_student`
- `student_topk_mass_under_teacher`
- `teacher_only_mass`
- `positive_advantage_token_rate`
- `positive_advantage_weight_mass`
- `sanitize_rewrite_rate`
- `raw_markdown_rate_before_loss`

判断标准不再是 `advantage > 0`，而是：

- overlap 是否上升；
- log-ratio 是否向 0 收敛；
- teacher-only mass 是否能被纳入训练；
- raw trajectory 是否越来越少被 sanitize 重写。

### Step 2: 保持 OPD on-policy，别在 loss 前重写 trajectory

二选一：

1. 严格路线：raw completion 如果不是纯代码，就 drop，不 sanitize 后重写。
2. 宽松路线：loss 用 raw generated tokens，sanitize 只用于日志和评测抽取，不替换 generated ids。

如果还想训练纯代码协议，建议单独做一个很小的 format SFT 或 rejection-sampling filter，不要把 sanitize 混进 OPD loss。

### Step 3: 改 top-k 策略

不要继续只跑 `only_stu + student_p`。

优先短跑对比：

| 策略 | 目的 |
|---|---|
| `union + teacher_p` | 让 teacher-only token 进入候选，给模型正向迁移通道 |
| `intersection + student_p` | 只在双方都认为可能的 token 上稳定对齐 |
| `only_tch + teacher_p` | 测 teacher top-k 是否真能提供更强 token，但风险是 off-manifold |

建议先每个 30-50 step，别直接 400 step。筛选标准：

- overlap 不下降；
- positive advantage mass 上升；
- raw markdown/rewrite rate 下降；
- EvalPlus smoke 的 HumanEval+ 不掉。

### Step 4: 真做 teacher-aligned prompt selection

对 target400 每题跑少量 probes，记录：

- student pass rate
- teacher pass rate
- teacher - student pass gap
- top-k overlap
- teacher-only mass
- raw compile/pure-code rate

保留：

- teacher pass rate > student pass rate；
- overlap 不低于 0.55 或 0.60；
- raw pure-code/compile rate 不是极低；
- 去掉 prompt 里明显诱导复制 asserts/demo tests 的样本。

这才是论文 recipe 对你项目真正有用的部分。

### Step 5: 改数据分布

target400 下一版不要再几乎全是 easy/introductory。建议：

- 保留 40%-50% easy/introductory 做格式稳定；
- 加 30%-40% interview/medium；
- 加 10%-20% HumanEval-like 但 decontaminated 的函数题；
- 训练集 prompt 里减少 visible test 的数量，避免模型继续复制 assert。

### Step 6: OPD 达标后再 GRPO

当前 OPD400 不建议直接长 GRPO，因为它已经把 HumanEval+ 拉低。只有满足任一条件才接：

- HumanEval+ 不低于 base；
- MBPP+ 或 LCB 明显超过 base，且 top-level assert / defensive rate 不升；
- top-k 诊断显示 teacher-only mass 被有效吸收。

否则 GRPO 很可能只是继续放大当前偏差。

## 面试/汇报用说法

> 我复盘后发现，这次 OPD 没有整体超过 base，不是因为训练没有跑通，而是 OPD 信号质量不足。第一，默认 only-student-top-k 只能重排 student 已有候选，不能把 teacher-only 的更优 token 显式引入；第二，我们为了 pure-code 评测做了 sanitize，但这会在 loss 前改写 student rollout，严格破坏 on-policy prefix；第三，APPS+TACO target400 主要是 easy/introductory，teacher-aligned 文件也只是 unscored copy，所以它更容易带来 MBPP/LCB 的局部格式收益，而不是 HumanEval+ 的泛化提升。下一版我会先修诊断口径和 sanitize/on-policy 问题，再跑 union/intersection top-k 策略和真实 teacher-aligned prompt selection。

