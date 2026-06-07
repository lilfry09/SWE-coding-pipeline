#!/usr/bin/env python3
"""Score rollout JSONL files and emit aggregate RL diagnostics."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from code_exec_reward import ExecutableCodeReward
from simple_training_utils import load_config, read_jsonl


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def safe_mean(values: list[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0


def safe_pstdev(values: list[float]) -> float:
    return float(statistics.pstdev(values)) if len(values) > 1 else 0.0


def summarize(scored_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rewards = [float(row["reward"]) for row in scored_rows]
    statuses = Counter(str(row.get("status", "")) for row in scored_rows)
    task_rewards: dict[str, list[float]] = defaultdict(list)
    for row in scored_rows:
        task_rewards[str(row.get("task_id"))].append(float(row["reward"]))
    group_stds = [safe_pstdev(values) for values in task_rewards.values()]

    total = len(scored_rows)
    compile_ok = sum(1 for row in scored_rows if row.get("compile_ok"))
    public_pass = sum(1 for row in scored_rows if int(row.get("public_total") or 0) and int(row.get("public_passed") or 0) == int(row.get("public_total") or 0))
    plus_pass = sum(1 for row in scored_rows if int(row.get("plus_total") or 0) and int(row.get("plus_passed") or 0) == int(row.get("plus_total") or 0))
    behavior = {
        "markdown": sum(1 for row in scored_rows if row.get("has_markdown")),
        "explanation": sum(1 for row in scored_rows if row.get("has_explanation")),
        "defensive_checks": sum(1 for row in scored_rows if int(row.get("defensive_checks") or 0) > 0),
        "top_level_asserts": sum(1 for row in scored_rows if int(row.get("top_level_asserts") or 0) > 0),
        "top_level_prints": sum(1 for row in scored_rows if int(row.get("top_level_prints") or 0) > 0),
    }
    return {
        "num_samples": total,
        "num_tasks": len(task_rewards),
        "reward_mean": safe_mean(rewards),
        "reward_std": safe_pstdev(rewards),
        "group_reward_std_mean": safe_mean(group_stds),
        "frac_reward_zero_std": sum(1 for value in group_stds if value == 0.0) / len(group_stds) if group_stds else 0.0,
        "compile_rate": compile_ok / total if total else 0.0,
        "public_pass_rate": public_pass / total if total else 0.0,
        "plus_pass_rate": plus_pass / total if total else 0.0,
        "error_type_distribution": dict(statuses),
        "behavior_distribution": behavior,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score generated rollouts with executable reward")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    reward_cfg = config.get("reward", {})
    reward = ExecutableCodeReward(
        timeout_seconds=float(args.timeout_seconds or reward_cfg.get("timeout_seconds", 3.0)),
        max_code_chars=int(reward_cfg.get("max_code_chars", 20000)),
        defensive_check_penalty=float(reward_cfg.get("defensive_check_penalty", 0.0)),
        max_defensive_penalty=float(reward_cfg.get("max_defensive_penalty", 0.0)),
        gate_defensive_penalty_by_prompt=bool(reward_cfg.get("gate_defensive_penalty_by_prompt", False)),
        top_level_statement_penalty=float(reward_cfg.get("top_level_statement_penalty", 0.0)),
        markdown_penalty=float(reward_cfg.get("markdown_penalty", 0.0)),
        explanation_penalty=float(reward_cfg.get("explanation_penalty", 0.0)),
        verbose=False,
    )

    rows = read_jsonl(args.input)
    scored_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        reward.score_batch(
            prompts=[row.get("prompt", "")],
            completions=[row.get("completion", "")],
            task_id=[row.get("task_id")],
            entry_point=[row.get("entry_point")],
            public_tests=[row.get("public_tests", [])],
            plus_tests=[row.get("plus_tests", [])],
        )
        result = reward.last_results[0]
        scored = dict(row)
        scored.update(asdict(result))
        scored["error_type"] = result.status
        scored_rows.append(scored)
        print(f"[{index}/{len(rows)}] {row.get('task_id')} reward={result.reward:.3f} status={result.status}", flush=True)

    output_path = Path(args.output).resolve()
    append_jsonl(output_path, scored_rows)
    summary = summarize(scored_rows)
    summary_path = Path(args.summary_output or output_path.with_suffix(".summary.json")).resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Scored rollouts: {output_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
