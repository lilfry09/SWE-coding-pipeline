# Repo-level Agent Data Pipeline (PR Coding Pipeline)

这个项目正在从零散的 `PR 数据处理脚本`，升级成一条面向长上下文 Agent 训练的**结构化数据生产流水线**。

目标是实现 **从 Function-level 到 Repo-level 的演进**，构造用于训练 Agent 的 F2P (Fail-to-Pass) 轨迹数据与 GRPO 强化学习端到端数据。

当前主线闭环：
`抓取 -> Patch结构化 -> 执行验证 (F2P) -> 质量打分 -> SFT/GRPO 数据组装`

## Repo Tree

```text
pr_coding_pipeline/
├── README.md                         # 项目总览：真实 PR -> repo-level Agent 数据
├── agent.md                          # Agent 设计与实验说明
├── PHASE2_3_GUIDE.md                 # Phase 2/3 操作指南
├── requirements.txt                  # pipeline 基础依赖
├── configs/
│   ├── pipeline.local.json           # 主流水线配置
│   ├── repos.txt                     # 目标 GitHub 仓库列表
│   ├── mini_swe_qwen.yaml            # mini-SWE-agent / Qwen 评测配置
│   └── qwen_litellm_registry.json    # 本地/远程模型服务注册信息
├── pipeline/
│   ├── schema.py                     # 跨阶段共享字段：patch、context、evidence、loss_mask
│   ├── step1_fetcher.py              # 抓取 merged PR，过滤 issue/test 信号
│   ├── step2_patch_parser.py         # 拆分 test_patch / fix_patch，合成 repair instruction
│   ├── step3_executor.py             # 生成 eval.py，可选执行 buggy/fixed 测试
│   ├── step4_scorer.py               # heuristic / LLM judge 质量评分与过滤
│   ├── step4_context_builder.py      # 构造 repo tree、relevant files、distractors、evidence chain
│   └── step5_formatter.py            # 组装 agent-style SFT JSONL 和 loss_mask
├── scripts/
│   ├── run_pipeline.py               # 一键串联主流水线
│   ├── run_phase1.py                 # Phase 1 调度：抓取、patch pair、评分
│   ├── run_phase2.py                 # Phase 2 调度：checkout、dual exec、验证、context、SFT
│   ├── run_phase3.py                 # Phase 3 调度：后续训练/评测扩展
│   ├── checkout_repos.py             # 根据 PR SHA 准备 buggy/fixed workspaces
│   ├── filter_verified_tasks.py      # F2P / anti-cheat 过滤
│   ├── prepare_repo_envs.py          # 准备 repo 环境
│   ├── train_sft.py                  # Agent SFT 训练入口
│   └── pipeline_utils.py             # JSONL、路径、OpenAI-compatible API 等通用工具
├── data/
│   ├── phase2_run*/                  # 一次流水线运行的中间 JSONL 产物
│   ├── workspaces*/                  # checkout 后的 buggy/fixed 仓库副本
│   ├── repo_cache/                   # GitHub 仓库缓存
│   └── ws_proxy*/                    # 代理/复现实验用 workspace
└── tests/
    └── test_pipeline_core.py         # pipeline 核心逻辑测试
```

核心数据流可以按文件产物理解：

```text
raw PR JSONL
  -> patch_pairs.jsonl
  -> scored_kept.jsonl
  -> dual_exec / verified JSONL
  -> context JSONL
  -> agent_sft.jsonl
```

其中 `repo tree` 不是这个 README 目录树本身，而是 `step4_context_builder.py`
从每个 buggy workspace 中抽取出的仓库文件列表，会和 `relevant_files`、
`distractor_files`、`failing_log`、`test_patch` 一起进入最终 Agent SFT prompt。

## 第 4 阶段：长上下文 Agent 数据构造路线

我们的流水线直接映射数据构造环节中的**真实 PR 路线**：

| 目录/文件 | 对应 PPT 逻辑 | 核心功能 |
| --- | --- | --- |
| `configs/` | 全局与各阶段配置 | 目标 repo 列表, tokens, 并发参数等 |
| `data/` | 流水线中间产物落盘 | 实现阶段解耦，包含 `raw/` 和 `processed/` |
| `pipeline/step1_fetcher.py` | PR fetch | 抓取真实 PR 数据，过滤低质量 PR，提取 Issue 描述 |
| `pipeline/step2_patch_parser.py` | test_patch / fix_patch 拆分 | 启发式规则拆分 PR，分离测试与实现代码，合成指令 |
| `pipeline/step3_executor.py` | repo checkout + buggy / fixed 双向执行 | 还原 buggy 快照，进行测试并收集 failing test log |
| `pipeline/step4_scorer.py` | quality scoring | 多维度评分，过滤低质量或难以复现的补丁 |
| `pipeline/step4_context_builder.py` | repo context / evidence | 读取 buggy workspace，组装 repo tree、relevant files、distractor files 与 evidence chain |
| `pipeline/step5_formatter.py`| 数据样本形态组装 | 将 Issue、Log、Repo Tree、Patch 组装为完整的证据链和 SFT 样本 |
| `scripts/run_pipeline.py` | 自动化串联 | 总控脚本，一键顺序执行流水线 1-5 步 |

*(原先的 Phase 1-3 架构脚本已迁移并重构在此流水线下，其他辅助脚本保留在 `scripts/`)*

## 快速开始

### 1. 安装依赖

```bash
cd /root/private_data/SWEagent_related/pr_coding_pipeline
python -m pip install -r requirements.txt

# 若需进行训练，安装额外依赖
pip install transformers datasets peft accelerate tensorboard
```

### 2. 配置环境变量

```bash
export GITHUB_TOKEN=YOUR_GITHUB_TOKEN
export LOCAL_QWEN_MODEL=/path/to/your/Qwen2.5-7B-Instruct
```

### 3. 一键运行完整流水线

```bash
# 执行 Phase 1 + Phase 2 的主流水线
python scripts/run_pipeline.py --config configs/pipeline.local.json

# 只跑已有 scored 数据之后的验证与格式化
python scripts/run_pipeline.py --skip-phase1 --phase2-input data/processed/scored_kept.jsonl
```

---

## 阶段说明细节

### Step 1: Fetcher (数据来源)
定向抓取真实 merged PR。支持活跃仓库过滤、issue 信号检测。

### Step 2: Patch Parser (补丁结构化)
针对长上下文，仅有 patch 文本不足以训练，需要拆解出明确的 `test_patch` (用于评估) 和 `fix_patch` (作为模型预测目标)。

### Step 3: Executor (执行验证 F2P)
**当前的核心瓶颈和最重要的 F2P 验证目标。**
- 自动 clone 并 checkout 到 buggy/fixed 状态
- 运行测试生成真实 failing test log，构建从 `issue -> log -> file -> patch` 的完整链条。

### Step 4: Scorer (质量过滤)
引入 LLM judge (如 OpenAI-compatible 接口)，对 patch 本身的业务逻辑价值、代码复杂度进行三维度打分。

### Step 5: Formatter (长上下文组装)
拼装**目标数据样本形态**：
包含 `repo tree` + `relevant files` + `distractor files`，输出为带 `loss_mask` 的 agent-style SFT 数据格式。

### 当前输出层级
- `gold`: F2P verified + anti-cheat pass + context/evidence 完整。
- `silver`: F2P verified，但 context 不完整。
- `bronze`: 尚未真实 F2P 验证的 patch/scored 样本。
