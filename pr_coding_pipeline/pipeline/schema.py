#!/usr/bin/env python3
"""Shared schema constants for PR coding pipeline JSONL rows.

这个文件只放跨阶段共享的数据结构和常量。这样每个 pipeline step
都能围绕同一套字段命名组织数据，避免 step4/step5 之间出现
`fix_patch`、`relevant_files`、`evidence_chain` 等字段含义不一致。
"""

from __future__ import annotations

from typing import Dict, List, TypedDict


class FilePatch(TypedDict, total=False):
    # 单个文件级 patch。step2 会把 GitHub PR files 拆成 test_patch/fix_patch。
    filename: str
    patch: str
    status: str


class ContextFile(TypedDict, total=False):
    # step4_context_builder 读取出来的上下文文件。
    # reason/source 用来解释为什么这个文件被放入 prompt，便于后续做 evidence analysis。
    path: str
    content: str
    source: str
    reason: str
    truncated: bool


class EvidenceItem(TypedDict, total=False):
    # 证据链中的一个节点：issue、failing log、relevant file、test patch 或 fix patch。
    # step5 会把这些节点渲染进 Agent SFT 的 user prompt。
    type: str
    content: str
    path: str
    reason: str
    command: str


class AgentSFTMessage(TypedDict, total=False):
    # 最终 agent-style SFT 的单条 message。
    # loss_mask=1 的 assistant 消息参与训练；user/tool/system 通常不参与 loss。
    role: str
    content: str
    name: str
    loss_mask: int
    masked: bool


REQUIRED_PATCH_PAIR_FIELDS = (
    # patch pair 阶段最小必需字段。后续 checkout、context、formatter 都依赖这些键。
    "id",
    "repo",
    "issue_text",
    "test_patch",
    "fix_patch",
)

VERIFICATION_KEY = "verification"
CONTEXT_KEYS = ("repo_tree", "relevant_files", "distractor_files", "evidence_chain")

# 数据质量层级：gold 表示 F2P 和上下文都完整；silver 只有验证；bronze 还未完全验证。
TIER_GOLD = "gold"
TIER_SILVER = "silver"
TIER_BRONZE = "bronze"


def has_context(row: Dict) -> bool:
    """Return whether a row has all context fields required by Agent SFT."""
    return all(row.get(key) for key in CONTEXT_KEYS)


def message_loss_mask(messages: List[Dict]) -> List[int]:
    """Extract per-message loss mask for trainers that expect a parallel mask list."""
    return [int(bool(message.get("loss_mask", 0))) for message in messages]
