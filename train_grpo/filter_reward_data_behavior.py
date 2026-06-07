#!/usr/bin/env python3
"""Filter reward data whose task semantics encourage defensive input checks."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from simple_training_utils import read_jsonl, split_train_val, write_jsonl


VALIDATION_PROMPT_RE = re.compile(
    r"\b("
    r"invalid|exception|error|typeerror|valueerror|assertionerror|"
    r"raise|raises|validate|validation|bad\s+input|wrong\s+input|"
    r"malformed|illegal|not\s+valid"
    r")\b",
    re.IGNORECASE,
)
SCRIPT_STYLE_RE = re.compile(
    r"\b(standard input|standard output|read from input|print the answer|interactive)\b",
    re.IGNORECASE,
)
DEFENSIVE_CODE_RE = re.compile(
    r"\bassert\s+isinstance\s*\("
    r"|\bif\s+not\s+isinstance\s*\("
    r"|\braise\s+(?:ValueError|TypeError|AssertionError)\b",
    re.IGNORECASE,
)


def joined_text(record: dict[str, Any], keys: tuple[str, ...]) -> str:
    values: list[str] = []
    for key in keys:
        value = record.get(key)
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, list):
            values.extend(str(item) for item in value)
        elif value is not None:
            values.append(str(value))
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        for key in ("name", "url"):
            if metadata.get(key):
                values.append(str(metadata[key]))
    return "\n".join(values)


def rejection_reason(record: dict[str, Any], *, exclude_validation_prompts: bool, exclude_script_style: bool) -> str | None:
    # 面试锚点：这一步过滤“题目语义本身鼓励异常处理/输入校验”的 reward task。
    # 否则 GRPO 很容易把 assert/raise 这种 defensive shortcut 当成高收益行为。
    prompt_text = joined_text(record, ("prompt",))
    test_text = joined_text(record, ("public_tests", "plus_tests"))
    reference_text = joined_text(record, ("canonical_solution", "reference_solution", "solution", "solutions"))

    if exclude_script_style and SCRIPT_STYLE_RE.search(prompt_text):
        # direct-code 评测希望模型返回函数；stdin/stdout 题会把输出协议带偏。
        return "script_style_prompt"
    if exclude_validation_prompts and VALIDATION_PROMPT_RE.search(prompt_text):
        # 如果 prompt 明确要求 invalid/error/raise，就不适合作为“减少防御式行为”的 reward 数据。
        return "validation_prompt"
    if reference_text and DEFENSIVE_CODE_RE.search(reference_text):
        # 参考解里已经有 defensive pattern 的题，会把模型往这个方向教。
        return "defensive_reference"
    if VALIDATION_PROMPT_RE.search(test_text):
        # 测试文本里出现异常/错误处理，也可能诱导模型学习输入校验 shortcut。
        return "validation_test_text"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter defensive/validation-heavy reward tasks")
    parser.add_argument("--input", default="./datasets/code_exec_external_apps_taco_passrate_raw.jsonl")
    parser.add_argument("--raw-output", default="./datasets/code_exec_external_apps_taco_behavior_raw.jsonl")
    parser.add_argument("--train-output", default="./datasets/code_exec_external_apps_taco_behavior_train.jsonl")
    parser.add_argument("--val-output", default="./datasets/code_exec_external_apps_taco_behavior_val.jsonl")
    parser.add_argument("--report-output", default="./datasets/code_exec_external_apps_taco_behavior_filter_report.jsonl")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-validation-prompts", action="store_true")
    parser.add_argument("--keep-script-style", action="store_true")
    args = parser.parse_args()

    records = read_jsonl(args.input)
    kept: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for record in records:
        reason = rejection_reason(
            record,
            exclude_validation_prompts=not args.keep_validation_prompts,
            exclude_script_style=not args.keep_script_style,
        )
        if reason is None:
            kept.append(record)
            reason = "kept"
        counts[reason] += 1
        reports.append(
            {
                "task_id": record.get("task_id"),
                "source": record.get("source"),
                "difficulty": record.get("difficulty"),
                "decision": reason,
            }
        )

    train_records, val_records = split_train_val(kept, seed=args.seed, val_ratio=args.val_ratio)
    write_jsonl(args.raw_output, kept)
    write_jsonl(args.train_output, train_records)
    write_jsonl(args.val_output, val_records)
    write_jsonl(args.report_output, reports)

    print("Filtered reward data by behavior")
    print(f"  input: {Path(args.input).resolve()} ({len(records)} samples)")
    print(f"  kept: {len(kept)}")
    for key, value in sorted(counts.items()):
        print(f"  {key}: {value}")
    print(f"  raw_output: {Path(args.raw_output).resolve()} ({len(kept)} samples)")
    print(f"  train_output: {Path(args.train_output).resolve()} ({len(train_records)} samples)")
    print(f"  val_output: {Path(args.val_output).resolve()} ({len(val_records)} samples)")
    print(f"  report_output: {Path(args.report_output).resolve()} ({len(reports)} samples)")


if __name__ == "__main__":
    main()
