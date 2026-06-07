#!/usr/bin/env python3
"""Prepare a mixed HumanEval+/MBPP+ executable GRPO ablation set."""

from __future__ import annotations

import argparse
import random
from typing import Any

from prepare_exec_grpo_data import load_evalplus_tasks
from simple_training_utils import load_config, resolve_path, split_train_val, write_jsonl


def source_rank(task: dict[str, Any]) -> tuple[int, str]:
    source = str(task.get("source", ""))
    if source.endswith(":humaneval"):
        return (0, str(task.get("task_id", "")))
    if source.endswith(":mbpp"):
        return (1, str(task.get("task_id", "")))
    return (2, str(task.get("task_id", "")))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare HumanEval+ + MBPP+ GRPO mix")
    parser.add_argument("--config", default="config_code_sft_grpo_evalplus_400_grpo.yaml")
    parser.add_argument("--target-total", type=int, default=421)
    parser.add_argument("--train-size", type=int, default=400)
    parser.add_argument("--max-plus-tests", type=int, default=None)
    parser.add_argument("--train-output", default=None)
    parser.add_argument("--val-output", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config.get("data", {})
    seed = int(data_cfg.get("shuffle_seed", config.get("project", {}).get("seed", 42)))
    max_plus_tests = (
        args.max_plus_tests
        if args.max_plus_tests is not None
        else int(data_cfg.get("max_evalplus_plus_tests", 20))
    )

    humaneval = load_evalplus_tasks("humaneval", limit=None, max_plus_tests=max_plus_tests)
    mbpp = load_evalplus_tasks("mbpp", limit=None, max_plus_tests=max_plus_tests)
    all_tasks = sorted(humaneval + mbpp, key=source_rank)
    if args.target_total and args.target_total < len(all_tasks):
        rng = random.Random(seed)
        humaneval_tasks = [row for row in all_tasks if row["source"] == "evalplus:humaneval"]
        mbpp_tasks = [row for row in all_tasks if row["source"] == "evalplus:mbpp"]
        remaining = max(0, args.target_total - len(humaneval_tasks))
        rng.shuffle(mbpp_tasks)
        all_tasks = humaneval_tasks + mbpp_tasks[:remaining]

    rng = random.Random(seed)
    all_tasks = sorted(all_tasks, key=lambda row: str(row.get("task_id", "")))
    rng.shuffle(all_tasks)

    if args.train_size > 0 and args.train_size < len(all_tasks):
        train_records = all_tasks[: args.train_size]
        val_records = all_tasks[args.train_size :]
    else:
        train_records, val_records = split_train_val(
            all_tasks,
            seed=seed,
            val_ratio=float(data_cfg.get("val_ratio", 0.05)),
        )

    train_output = resolve_path(args.train_output or data_cfg.get("exec_train_output"))
    val_output = resolve_path(args.val_output or data_cfg.get("exec_val_output"))
    if train_output is None or val_output is None:
        raise ValueError("Train/val output paths must be configured")

    write_jsonl(train_output, train_records)
    write_jsonl(val_output, val_records)

    def count_source(rows: list[dict[str, Any]], source: str) -> int:
        return sum(1 for row in rows if row.get("source") == source)

    print("Prepared EvalPlus GRPO mix")
    print(f"  target_total: {args.target_total}")
    print(f"  kept_total: {len(all_tasks)}")
    print(f"  train_output: {train_output} ({len(train_records)} samples)")
    print(f"    humaneval: {count_source(train_records, 'evalplus:humaneval')}")
    print(f"    mbpp: {count_source(train_records, 'evalplus:mbpp')}")
    print(f"  val_output: {val_output} ({len(val_records)} samples)")
    print(f"    humaneval: {count_source(val_records, 'evalplus:humaneval')}")
    print(f"    mbpp: {count_source(val_records, 'evalplus:mbpp')}")
    print(f"  max_plus_tests: {max_plus_tests}")


if __name__ == "__main__":
    main()
