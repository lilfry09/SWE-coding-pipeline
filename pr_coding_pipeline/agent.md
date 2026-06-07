# AGENT.md

## 项目定位

`pr_coding_pipeline` 的目标不是“多抓一点 GitHub 数据”，而是用尽可能低的成本，把高信噪比 PR 改动加工成可训练、可验证、可汇报的代码补丁数据资产。

主线闭环是：

`抓取 -> 廉价粗筛 -> patch 结构化 -> 轻量打分 -> 执行验证 -> SFT -> 评估汇报`

这份文档以你的 14 天计划表为主轴，同时标注当前仓库已经实现到哪一步、还缺什么。

## 总体原则

- 先做便宜过滤，再做昂贵验证，保持算力 ROI 最大化。
- 先保信号纯度，再扩样本规模，避免噪声把后续 SFT/RL 梯度稀释掉。
- 每一步都尽量落成独立 JSONL 产物，支持断点续跑、抽样审计和复现实验。
- 规则尽量可解释，LLM 尽量做增益而不是替代全部规则。
- 优先跑通闭环，再追求复杂系统和榜单结果。

## 当前仓库现状

### 已有目录

- `configs/repos.txt`
- `configs/pipeline.local.json`
- `data/raw/`
- `scripts/`

### 已有脚本

- `scripts/collect_github_prs.py`
- `scripts/stage1_filter.py`
- `scripts/build_patch_pairs.py`
- `scripts/score_patch_pairs.py`
- `scripts/prepare_repo_envs.py`
- `scripts/run_dual_exec.py`
- `scripts/filter_verified_tasks.py`
- `scripts/build_agent_sft.py`
- `scripts/curate_by_difficulty.py`
- `scripts/run_phase1.py`

### 当前实现结论

- `Phase 1` 已可一键跑完抓取、粗筛、patch 拆分和质量打分。
- `Phase 2` 已具备 repo checkout、双向执行、F2P 过滤和 agent SFT 导出主链路，但执行环境闭环仍待增强。
- `Phase 3` 已有难度筛选入口和训练脚本，但缺真正的推理验证与失败归因工具。
- `Phase 4` 缺指标汇总、可视化、Demo 与汇报材料自动化。

## 14 天计划总览

### Phase 1：数据抓取与廉价粗筛（Day 1-4）

核心逻辑：借鉴 Seed-Coder 的“两阶段过滤”，先用极低成本挡掉 80% 噪声，把贵算力留给执行验证。

| 天数 | 目标 | 核心动作 | 交付物 | 当前仓库状态 |
| --- | --- | --- | --- | --- |
| Day 1 | 定向抓取 | 抓 500 个 Python PR，条件包括带 issue、含 test 变更、文件 < 15、变更行 < 500、近 2 年活跃 | `raw_500.json` | 已有主功能 |
| Day 2 | 启发式粗筛 | SHA256 去重 + 语法检查 + 过滤纯文档/无代码片段 | `filtered.json` | 已有简化版 |
| Day 3 | Patch 分离与指令合成 | 拆 `test_patch` / `fix_patch`，基于 issue 生成任务描述 | `patch_pairs.jsonl` | 已有启发式版本 |
| Day 4 | 轻量质量打分 | 用 LLM 按 3 维度打分并过滤低分样本 | `scored.jsonl` | 已实现，支持 heuristic + OpenAI-compatible judge |

#### Day 1 对应现有代码

- `scripts/collect_github_prs.py`
- `scripts/run_phase1.py`
- `configs/repos.txt`
- `configs/pipeline.local.json`

当前已落地规则：

- merged PR
- linked issue signal，例如 `fixes #123`
- 含测试文件改动
- `max_changed_files=15`
- `max_total_changes=500`
- 活跃仓库过滤

主要差距：

- 当前使用的是 `requests` 调 GitHub API，不是 `github3.py`
- 当前交付物命名更接近 `prs_raw_500.jsonl`

#### Day 2 对应现有代码

- `scripts/stage1_filter.py`

当前已实现：

- SHA256 去重
- 纯文档过滤
- 无代码文件过滤
- 对 Python 文件执行“base 文件内容 + patch 应用后”的完整文件语法检查
- 当缺少 `base_sha`、GitHub 上下文不可得或 patch 应用失败时，默认保守放行并统计原因

主要差距：

- 目前还没有接入 Tree-sitter
- 语法检查目前更像 Python-only 的轻量 baseline

#### Day 3 对应现有代码

- `scripts/build_patch_pairs.py`

当前已实现：

- 用文件名启发式划分 `test_patch`
- 其余文件归为 `fix_patch`
- 基于 PR 标题、描述、仓库和 PR 编号合成 instruction
- 支持 `--require-both`

主要差距：

- 当前没有真正调用本地 7B 模型做 patch 分离
- instruction synthesis 仍然偏模板化

#### Day 4 对应现有代码

- `scripts/score_patch_pairs.py`

当前已实现：

- `issue_relevance / code_existence / baseline_difficulty` 三维度评分
- 阈值过滤与 `scored.jsonl` 输出
- heuristic backend
- OpenAI-compatible judge backend
- LLM 失败时回退 heuristic

主要差距：

- 还没有更细的 checklist 维度拆解
- 还没有单独的打分审计报表

### Phase 2：验证器生成与执行过滤（Day 5-8）

核心逻辑：借鉴 SWE-smith 的 F2P 过滤 + SWE-Universe 防作弊。执行反馈是最贵但最干净的信号。

| 天数 | 目标 | 核心动作 | 交付物 | 当前仓库状态 |
| --- | --- | --- | --- | --- |
| Day 5 | 环境构建 | 先配 10-15 个基础 repo 环境，尽量复用 layer，卡住时先借 SWE-bench 镜像 | 基础 Docker 镜像 | 已实现脚手架 |
| Day 6 | 生成 eval 与双向执行 | LLM 写 `eval.py`，在 buggy/fixed 两个状态都执行，记录 exit code | 执行日志 + 原始结果 | 已实现 bundle 生成，执行依赖 checkout |
| Day 7 | F2P 过滤与防作弊 | 仅保留 `buggy!=0 且 fixed=0`，并拦截 `grep`/硬编码作弊 | `verified_50.jsonl` | 已实现规则版 |
| Day 8 | 格式化与轨迹拼接 | 转多轮对话格式，Observation 严格不算 loss，以 `submit` 结尾 | `sft_train.jsonl` | 已实现基础 agent SFT 格式 |

这一阶段仓库里目前缺的关键能力：

- repo 真实依赖安装和镜像构建闭环
- commit 切换与 checkout 自动化
- 更强的 `eval.py` 生成逻辑，而不只是规则推断
- 更完善的防作弊规则和 LLM 二次审查

和当前仓库的最近连接点：

- `prepare_repo_envs.py` 生成 repo 级环境 manifest
- `run_dual_exec.py` 生成 `eval.py` bundle，并在有 checkout 时执行
- `filter_verified_tasks.py` 做 F2P + anti-cheat 过滤
- `build_agent_sft.py` 导出带 `loss_mask` 的 agent SFT 样本

### Phase 3：难度调度与 1.5B SFT（Day 9-11）

核心逻辑：借鉴 daVinci-Env 的难度过滤。真正影响算力 ROI 的不是样本总量，而是样本难度分布。

| 天数 | 目标 | 核心动作 | 交付物 | 当前仓库状态 |
| --- | --- | --- | --- | --- |
| Day 9 | 难度初筛 | 基座模型 rollout 2 次，过滤 0% 和 100% 通过率，只留 30%-70% | `curated_30.jsonl` | 已实现 rollout 结果筛选脚本 |
| Day 10 | 1.5B Instruct SFT | 用 Unsloth 或 LLaMA-Factory 跑 LoRA，监控 Loss | LoRA 权重 + 训练日志 | 未实现 |
| Day 11 | 推理验证与失败分析 | 抽样检查格式合规率、工具调用、路径 hallucination | `eval_report.md` | 未实现 |

当前仓库与这一阶段的关系：

- `curate_by_difficulty.py` 已能按 pass rate 过滤 rollout 结果
- `build_agent_sft.py` 已能产出基础 agentic 多轮 SFT 数据
- 但还没有真正的 rollout 执行器、训练脚本和失败模式归因工具

### Phase 4：评估、复盘与 Mentor 汇报（Day 12-14）

核心逻辑：研究型实习更看重“闭环可复现”和“问题定位能力”，不只是单点指标。

| 天数 | 目标 | 核心动作 | 交付物 | 当前仓库状态 |
| --- | --- | --- | --- | --- |
| Day 12 | 指标整理与可视化 | 画过滤漏斗、Loss 曲线、难度分布图，整理指标表 | `metrics_dashboard.png` | 未实现 |
| Day 13 | 1 页纸汇报与 Demo | 写 1 页提纲，录终端跑 eval + 模型推理视频 | `report_1pager.md` + 视频 | 未实现 |
| Day 14 | 模拟答辩与 Q&A | 预演导师高频问题，整理备用答案 | 答辩话术 | 未实现 |

## 论文设计如何映射到本仓库

| 论文核心设计 | 落在计划的哪一步 | 对本项目的含义 |
| --- | --- | --- |
| Seed-Coder 两阶段过滤 | Day 2 廉价粗筛 -> Day 7 执行验证 | 先挡掉便宜噪声，再把贵算力花在真正值得验证的样本上 |
| Qwen Checklist 打分 | Day 4 轻量质量打分 | 先抓 3 个核心维度，不必一上来做完整高成本评分 |
| SWE-smith F2P 过滤 | Day 7 F2P 过滤 | 只保留 buggy 失败且 fixed 成功的样本，保护奖励信号纯度 |
| SWE-Universe 防作弊 | Day 7 防作弊 | 低成本阻断假验证器和硬编码捷径，避免训练数据中毒 |
| daVinci-Env 难度过滤 | Day 9 难度初筛 | 保留能力前沿样本，让单位 GPU 时间的信息增益更高 |

## 当前建议的实现优先级

如果接下来按你的计划继续做，推荐优先顺序是：

1. 把 Day 6 的真实 checkout 准备和双向执行闭环补齐。
2. 把 Day 5 的环境脚手架升级成可复用镜像构建流程。
3. 增强 Day 7 防作弊和 Day 8 轨迹拼接的真实性。
4. 最后再接 LoRA 训练和评估看板，不要本末倒置。

原因很简单：

- Phase 2 决定信号纯度
- Phase 3 决定训练是否稳定
- Phase 4 决定你能不能把结果讲清楚

## 当前可直接运行的部分

### 安装

```bash
cd /root/private_data/SWEagent_related/pr_coding_pipeline
python -m pip install -r requirements.txt
```

### 环境变量

```bash
export GITHUB_TOKEN=YOUR_TOKEN
export LOCAL_QWEN_MODEL=/root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct
```

### 运行现有 Phase 1 骨架

```bash
python scripts/run_phase1.py --config configs/pipeline.local.json
```

### 单独运行 patch 打分

```bash
python scripts/score_patch_pairs.py \
  --input data/processed/patch_pairs.jsonl \
  --output data/processed/scored.jsonl \
  --filtered-output data/processed/scored_kept.jsonl
```

### 导出 agent SFT 数据

```bash
python scripts/build_agent_sft.py \
  --input data/phase2_output/04_context.jsonl \
  --output data/phase2_output/05_agent_sft.jsonl
```

## Agent 在这个目录下的工作准则

- 优先保持 JSONL schema 稳定，不轻易改动已存在字段名。
- 新增脚本时，优先拆成单步可复用工具，不要把所有逻辑塞进一个入口。
- 对每一步都保留统计信息，例如 kept、skipped、过滤原因分布。
- 能用启发式先拿 baseline 的，不急着第一版就上复杂模型。
- 做执行验证时，必须把“防作弊”和“观测日志”作为一等公民，而不是事后补丁。

## 一句话结论

这个仓库现在最适合被定位成：一个正在从 `PR 数据处理脚本集合` 升级为 `面向 agent coding 的可验证训练数据流水线` 的工程。你的 14 天计划是非常合理的主线，其中 `Phase 1` 已经有基础，`Phase 2` 是最关键的断点，`Phase 3-4` 则决定这条线最终能不能形成真正有说服力的实习闭环。
