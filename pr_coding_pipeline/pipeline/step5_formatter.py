#!/usr/bin/env python3
"""Convert verified tasks into agent-style multi-turn SFT data.

这个阶段把前面构造出的 issue、repo context、failing log 和 reference patch
渲染成多轮 agent 训练样本。核心不是简单拼 prompt，而是用 loss_mask
明确哪些 message 是观察条件，哪些 assistant message 是训练目标。
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

from pipeline_utils import ensure_parent_dir, iter_jsonl, safe_text, shorten, split_train_val
from pipeline.schema import message_loss_mask


SYSTEM_PROMPT = (
    "你是严谨的软件工程修复助手。"
    "先根据失败观测定位问题，再给出最小必要补丁。"
    "当你完成补丁时，最后一行必须输出 submit。"
)


def render_patch_block(title: str, rows: List[Dict]) -> str:
    """Render file-level patches into a readable markdown-like block."""
    parts = []
    for row in rows:
        filename = safe_text((row or {}).get("filename"))
        patch = safe_text((row or {}).get("patch"))
        if filename and patch:
            parts.append(f"### {title}: {filename}\n{patch}")
    return "\n\n".join(parts)


def render_context_files(title: str, rows: List[Dict], limit: int) -> str:
    """Render relevant/distractor files with reasons and per-file truncation."""
    parts = []
    for row in rows:
        path = safe_text((row or {}).get("path"))
        content = safe_text((row or {}).get("content"))
        reason = safe_text((row or {}).get("reason"))
        if not path:
            continue
        header = f"### {title}: {path}"
        if reason:
            header += f"\nReason: {reason}"
        parts.append(f"{header}\n{shorten(content, limit)}")
    return "\n\n".join(parts)


def render_evidence_chain(rows: List[Dict]) -> str:
    """Render the compact evidence chain shown to the agent."""
    lines = []
    for idx, row in enumerate(rows, start=1):
        kind = safe_text((row or {}).get("type"))
        path = safe_text((row or {}).get("path"))
        reason = safe_text((row or {}).get("reason"))
        label = kind
        if path:
            label += f": {path}"
        if reason:
            label += f" ({reason})"
        if label:
            lines.append(f"{idx}. {label}")
    return "\n".join(lines)


def build_user_prompt(obj: Dict) -> str:
    """Build the long-context user prompt for one repo-level repair sample."""
    parts = [
        # Basic task identity: enough to orient the model before long context appears.
        f"[Repo]\n{safe_text(obj.get('repo'))}",
        f"[PR]\n{obj.get('pr_number')}",
        f"[Instruction]\n{safe_text(obj.get('instruction') or obj.get('title'))}",
        f"[Issue]\n{safe_text(obj.get('issue_text'))}",
    ]
    repo_tree = safe_text(obj.get("repo_tree"))
    if repo_tree:
        # Repo tree gives file-localization signal, but is truncated to keep prompt budget bounded.
        parts.append(f"[Repo Tree]\n{shorten(repo_tree, 12000)}")
    relevant = render_context_files("Relevant File", obj.get("relevant_files") or [], 9000)
    if relevant:
        # Relevant files are usually reference-patch files read from the buggy workspace.
        parts.append(f"[Relevant Files]\n{relevant}")
    distractors = render_context_files("Distractor File", obj.get("distractor_files") or [], 5000)
    if distractors:
        # Distractors make file localization less trivial and teach the model to ignore nearby noise.
        parts.append(f"[Distractor Files]\n{distractors}")
    evidence = render_evidence_chain(obj.get("evidence_chain") or [])
    if evidence:
        # Evidence chain is a compact "why these files matter" summary.
        parts.append(f"[Evidence Chain]\n{evidence}")
    command = safe_text(obj.get("run_command"))
    if command:
        parts.append(f"[Eval Command]\n{command}")
    test_patch = render_patch_block("TEST_PATCH", obj.get("test_patch") or [])
    if test_patch:
        # Test patch is included as executable specification; fix patch remains the answer target.
        parts.append(f"[Reference Test Patch]\n{shorten(test_patch, 5000)}")
    return "\n\n".join([p for p in parts if p]).strip()


def build_observation(obj: Dict) -> str:
    """Build the tool observation from buggy execution logs."""
    buggy = obj.get("buggy") or {}
    payload = (buggy.get("eval_payload") or {}) if isinstance(buggy, dict) else {}
    stdout = safe_text(payload.get("stdout") or buggy.get("stdout"))
    stderr = safe_text(payload.get("stderr") or buggy.get("stderr"))
    text = "[Buggy Eval Output]\n"
    if stdout:
        text += shorten(stdout, 5000)
    if stderr:
        text += "\n\n[Buggy Eval Error]\n" + shorten(stderr, 3000)
    if not stdout and not stderr:
        # Some samples are not executed yet; keep a stable tool message so schema stays consistent.
        text += "No execution logs available; rely on test_patch and issue_text."
    return text


def build_final_answer(obj: Dict) -> str:
    """Build the supervised assistant target: proposed fix patch plus final submit."""
    fix_patch = render_patch_block("FIX_PATCH", obj.get("fix_patch") or [])
    if not fix_patch:
        # Fallback for rows produced by model completions instead of reference patch pairs.
        fix_patch = shorten(safe_text(obj.get("completion")), 5000)
    return (
        "我会按失败观测做最小修复，并保留测试约束。\n\n"
        "[Proposed Patch]\n"
        f"{fix_patch}\n\n"
        "submit"
    ).strip()


def build_messages(obj: Dict) -> List[Dict]:
    """Build a fixed multi-turn agent trajectory with explicit loss masks."""
    return [
        # system/user/tool are conditioning context, not supervised answer tokens.
        {"role": "system", "content": SYSTEM_PROMPT, "loss_mask": 0},
        {"role": "user", "content": build_user_prompt(obj), "loss_mask": 0},

        # Assistant turns are trainable. This first short turn teaches the agent to acknowledge
        # the evaluation observation before producing the final patch.
        {"role": "assistant", "content": "我先根据失败观测定位问题。", "loss_mask": 1},
        {
            "role": "tool",
            "name": "run_eval",
            "content": build_observation(obj),
            "loss_mask": 0,
            # masked=True records that the raw tool log can be hidden/compressed by trainers.
            "masked": True,
        },
        {"role": "assistant", "content": build_final_answer(obj), "loss_mask": 1},
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build agent-style SFT data from verified tasks")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", type=str, default="", help="Write all rows to a single JSONL file")
    ap.add_argument("--train-output", type=str, default="", help="Write train split JSONL")
    ap.add_argument("--val-output", type=str, default="", help="Write val split JSONL")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    args = ap.parse_args()

    use_combined = bool(args.output)
    use_split = bool(args.train_output or args.val_output)
    if not use_combined and not use_split:
        raise ValueError("Provide --output or both --train-output and --val-output")
    if use_split and not (args.train_output and args.val_output):
        raise ValueError("--train-output and --val-output must be provided together")

    if use_combined:
        ensure_parent_dir(args.output)
    if use_split:
        ensure_parent_dir(args.train_output)
        ensure_parent_dir(args.val_output)

    combined_n = 0
    train_n = 0
    val_n = 0
    combined_fp = open(args.output, "w", encoding="utf-8") if use_combined else None
    f_train = open(args.train_output, "w", encoding="utf-8") if use_split else None
    f_val = open(args.val_output, "w", encoding="utf-8") if use_split else None
    try:
        for obj in iter_jsonl(args.input):
            uid = safe_text(obj.get("id"))
            if not uid:
                # Stable ids are needed for deterministic split and traceability.
                continue
            messages = build_messages(obj)
            row = {
                "id": uid,
                "messages": messages,
                # Some trainers prefer a separate mask array rather than per-message mask fields.
                "loss_mask": message_loss_mask(messages),
                "evidence_chain": obj.get("evidence_chain") or [],
                "data_tier": obj.get("data_tier"),
                "meta": {
                    "repo": obj.get("repo"),
                    "pr_number": obj.get("pr_number"),
                    "run_command": obj.get("run_command"),
                    "verification": obj.get("verification"),
                    "context_status": obj.get("context_status"),
                    "data_tier": obj.get("data_tier"),
                },
            }

            if combined_fp is not None:
                combined_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                combined_n += 1

            if f_train is not None and f_val is not None:
                split = split_train_val(uid, args.val_ratio)
                if split == "val":
                    f_val.write(json.dumps(row, ensure_ascii=False) + "\n")
                    val_n += 1
                else:
                    f_train.write(json.dumps(row, ensure_ascii=False) + "\n")
                    train_n += 1
    finally:
        if combined_fp is not None:
            combined_fp.close()
        if f_train is not None:
            f_train.close()
        if f_val is not None:
            f_val.close()

    parts = []
    if use_combined:
        parts.append(f"rows={combined_n}")
    if use_split:
        parts.append(f"train={train_n} val={val_n}")
    print(f"[done] {' '.join(parts)}")


if __name__ == "__main__":
    main()
