# Phase 2 & 3 使用指南

## 概述

这份文档说明如何运行 Phase 2（执行验证）和 Phase 3（SFT 训练）的完整流程。

## 前置条件

### 1. 环境准备

```bash
cd /root/private_data/SWEagent_related/pr_coding_pipeline
python -m pip install -r requirements.txt

# 额外安装训练依赖
pip install transformers datasets peft accelerate tensorboard
```

### 2. 环境变量

```bash
export GITHUB_TOKEN=your_github_token
export OPENAI_API_KEY=your_api_key  # 如果使用 LLM 打分
export OPENAI_BASE_URL=http://localhost:8000/v1  # 本地模型 API
```

### 3. Phase 1 数据准备

确保你已经运行了 Phase 1 并得到了 scored patch pairs：

```bash
# 如果还没运行 Phase 1
python scripts/run_phase1.py --config configs/pipeline.local.json

# 输出应该在: data/processed/scored.jsonl
```

## Phase 2: 执行验证

Phase 2 会自动完成以下步骤：
1. Checkout repos 到 buggy/fixed 状态
2. 生成 eval.py 并执行双向测试
3. F2P 过滤（buggy 失败 + fixed 成功）
4. 防作弊检查
5. 构造 repo tree / relevant files / distractor files / evidence chain
6. 转换为 agent SFT 格式

### 基础运行

```bash
python scripts/run_phase2.py \
  --input data/processed/scored.jsonl \
  --output-dir data/phase2_output \
  --workspace-root data/workspaces \
  --cache-dir data/repo_cache \
  --bundle-dir data/eval_bundles \
  --max-tasks 50
```

### 参数说明

- `--input`: Phase 1 输出的 scored.jsonl
- `--output-dir`: Phase 2 所有输出的目录
- `--workspace-root`: 存放 buggy/fixed checkout 的工作目录
- `--cache-dir`: Git repo 缓存目录（避免重复 clone）
- `--bundle-dir`: eval.py 脚本存放目录
- `--max-tasks`: 处理的最大任务数（0=全部）
- `--timeout-sec`: 每个测试的超时时间（默认 300 秒）

### 启用 LLM 防作弊审查

```bash
python scripts/run_phase2.py \
  --input data/processed/scored.jsonl \
  --output-dir data/phase2_output \
  --workspace-root data/workspaces \
  --cache-dir data/repo_cache \
  --bundle-dir data/eval_bundles \
  --llm-review \
  --judge-model qwen2.5-7b-instruct \
  --base-url http://localhost:8000/v1
```

### Phase 2 输出文件

```
data/phase2_output/
├── 01_checkout.jsonl       # Checkout 状态
├── 02_dual_exec.jsonl      # 执行结果
├── 03_verified.jsonl       # F2P 过滤后的验证样本
├── 03_audit.jsonl          # 完整审计日志
├── 04_context.jsonl        # 长上下文与证据链数据
└── 05_agent_sft.jsonl      # Agent SFT 格式数据
```

## Phase 3: SFT 训练

Phase 3 会：
1. 可选地按 rollout 结果做难度筛选
2. 使用 LoRA 对 Qwen2.5-7B 进行 SFT
3. 保存 checkpoint 和最终模型

### 基础运行（使用 LoRA）

```bash
python scripts/run_phase3.py \
  --input data/phase2_output/05_agent_sft.jsonl \
  --output-dir data/phase3_output \
  --model-path /root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct \
  --skip-curation \
  --use-lora \
  --lora-r 64 \
  --batch-size 4 \
  --gradient-accumulation-steps 4 \
  --learning-rate 2e-5 \
  --num-epochs 3 \
  --bf16
```

### 参数说明

**数据参数：**
- `--input`: Phase 2 输出的 agent SFT 数据
- `--output-dir`: 训练输出目录
- `--val-ratio`: 验证集比例（默认 0.1）
- `--rollout-results`: Day 9 rollout 结果；如果不传，需要显式使用 `--skip-curation`

**模型参数：**
- `--model-path`: 基座模型路径
- `--max-length`: 最大序列长度（默认 4096）

**LoRA 参数：**
- `--use-lora`: 启用 LoRA
- `--lora-r`: LoRA rank（默认 64）

**训练参数：**
- `--batch-size`: 每设备 batch size
- `--gradient-accumulation-steps`: 梯度累积步数
- `--learning-rate`: 学习率
- `--num-epochs`: 训练轮数
- `--bf16`: 使用 bfloat16（推荐）
- `--fp16`: 使用 float16

### Phase 3 输出文件

```
data/phase3_output/
├── 01_curated.jsonl        # 难度筛选后的数据（如果启用）
├── 02_train.jsonl          # 训练集
├── 02_val.jsonl            # 验证集
└── checkpoints/            # 训练 checkpoint
    ├── checkpoint-500/
    ├── checkpoint-1000/
    └── final/              # 最终模型
```

## 完整流程示例

### 小规模测试（50 个样本）

```bash
# Phase 2: 执行验证
python scripts/run_phase2.py \
  --input data/processed/scored.jsonl \
  --output-dir data/test_phase2 \
  --workspace-root data/test_workspaces \
  --cache-dir data/repo_cache \
  --bundle-dir data/test_bundles \
  --max-tasks 50 \
  --timeout-sec 180

# Phase 3: SFT 训练
python scripts/run_phase3.py \
  --input data/test_phase2/05_agent_sft.jsonl \
  --output-dir data/test_phase3 \
  --model-path /root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct \
  --skip-curation \
  --use-lora \
  --batch-size 2 \
  --num-epochs 1 \
  --bf16
```

### 生产规模运行

```bash
# Phase 2: 全量执行验证
python scripts/run_phase2.py \
  --input data/processed/scored.jsonl \
  --output-dir data/phase2_full \
  --workspace-root data/workspaces \
  --cache-dir data/repo_cache \
  --bundle-dir data/eval_bundles \
  --llm-review \
  --judge-model qwen2.5-7b-instruct \
  --base-url http://localhost:8000/v1

# Phase 3: 完整训练
python scripts/run_phase3.py \
  --input data/phase2_full/05_agent_sft.jsonl \
  --output-dir data/phase3_full \
  --model-path /root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct \
  --skip-curation \
  --use-lora \
  --lora-r 64 \
  --batch-size 4 \
  --gradient-accumulation-steps 4 \
  --learning-rate 2e-5 \
  --num-epochs 3 \
  --bf16
```

## 单独运行各个步骤

如果你想更细粒度地控制流程，可以单独运行各个脚本：

### Phase 2 单步运行

```bash
# Step 1: Checkout repos
python scripts/checkout_repos.py \
  --input data/processed/scored.jsonl \
  --output data/phase2/01_checkout.jsonl \
  --workspace-root data/workspaces \
  --cache-dir data/repo_cache \
  --max-tasks 50

# Step 2: Dual execution
python scripts/run_dual_exec.py \
  --input data/phase2/01_checkout.jsonl \
  --output data/phase2/02_dual_exec.jsonl \
  --bundle-dir data/eval_bundles \
  --workspace-root data/workspaces \
  --execute

# Step 3: F2P filter
python scripts/filter_verified_tasks.py \
  --input data/phase2/02_dual_exec.jsonl \
  --output data/phase2/03_verified.jsonl \
  --audit-output data/phase2/03_audit.jsonl

# Step 4: Repo context + evidence chain
python scripts/build_context.py \
  --input data/phase2/03_verified.jsonl \
  --output data/phase2/04_context.jsonl

# Step 5: Agent SFT format
python scripts/build_agent_sft.py \
  --input data/phase2/04_context.jsonl \
  --output data/phase2/05_agent_sft.jsonl
```

### Phase 3 单步运行

```bash
# 直接运行训练脚本
python scripts/train_sft.py \
  --train-data data/phase2/05_agent_sft.jsonl \
  --model-path /root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct \
  --output-dir data/phase3/checkpoints \
  --use-lora \
  --batch-size 4 \
  --num-epochs 3 \
  --bf16
```

## 常见问题

### 1. Git clone 失败

**问题**: 某些 repo clone 超时或失败

**解决**: 
- 检查网络连接
- 增加 `--cache-dir` 中已有的 repo 会被复用
- 失败的任务会被跳过，不影响其他任务

### 2. 执行超时

**问题**: 测试执行时间过长

**解决**:
- 调整 `--timeout-sec` 参数
- 检查测试命令是否合理
- 某些 repo 的测试可能确实很慢

### 3. 内存不足

**问题**: 训练时 OOM

**解决**:
- 减小 `--batch-size`
- 增加 `--gradient-accumulation-steps`
- 减小 `--max-length`
- 使用 `--fp16` 或 `--bf16`

### 4. F2P 过滤后样本太少

**问题**: 验证通过的样本数量很少

**解决**:
- 检查 Phase 1 的质量打分阈值
- 查看 `03_audit.jsonl` 了解过滤原因
- 调整测试命令生成逻辑
- 某些 repo 可能确实难以自动验证

## 监控训练进度

```bash
# 使用 tensorboard 查看训练曲线
tensorboard --logdir data/phase3_output/checkpoints

# 查看训练日志
tail -f data/phase3_output/checkpoints/trainer_log.txt
```

## 下一步

训练完成后，你可以：

1. **评估模型**: 在测试集上评估模型性能
2. **推理测试**: 使用训练好的模型进行代码生成
3. **RL 训练**: 基于 SFT 模型进行强化学习
4. **迭代优化**: 根据结果调整数据过滤和训练策略

## 注意事项

1. **磁盘空间**: Phase 2 会 checkout 大量 repo，确保有足够磁盘空间
2. **Git 配置**: 确保 git 配置正确，可以访问 GitHub
3. **API 限流**: 如果使用 LLM 审查，注意 API 调用频率
4. **训练时间**: 完整训练可能需要数小时到数天，建议使用 tmux/screen
