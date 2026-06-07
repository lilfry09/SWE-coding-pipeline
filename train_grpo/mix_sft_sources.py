#!/usr/bin/env python3
"""Mix public-code and PR-pipeline SFT sources into the active SFT raw JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from simple_training_utils import load_config, read_jsonl, resolve_path, write_jsonl


def stable_key(row: dict[str, Any]) -> str:
    task_id = row.get("task_id")
    if task_id:
        return str(task_id)
    payload = json.dumps(
        {
            "instruction": row.get("instruction") or row.get("prompt") or row.get("question"),
            "output": row.get("output") or row.get("response") or row.get("answer"),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_optional(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.exists():
        return []
    return read_jsonl(path)


def sample_rows(rows: list[dict[str, Any]], count: int, rng: random.Random) -> list[dict[str, Any]]:
    if count <= 0 or not rows:
        return []
    shuffled = list(rows)
    rng.shuffle(shuffled)
    return shuffled[: min(count, len(shuffled))]


def compute_counts(public_n: int, pr_n: int, total: int | None, public_ratio: float) -> tuple[int, int]:
    available_total = public_n + pr_n
    if public_ratio >= 1.0:
        target_total = min(int(total), public_n) if total else public_n
        return target_total, 0
    if public_ratio <= 0.0:
        target_total = min(int(total), pr_n) if total else pr_n
        return 0, target_total

    target_total = min(int(total), available_total) if total else available_total
    if target_total <= 0:
        return 0, 0
    public_target = min(public_n, int(round(target_total * public_ratio)))
    pr_target = min(pr_n, target_total - public_target)
    leftover = target_total - public_target - pr_target
    if leftover > 0 and public_target < public_n:
        add = min(leftover, public_n - public_target)
        public_target += add
        leftover -= add
    if leftover > 0 and pr_target < pr_n:
        pr_target += min(leftover, pr_n - pr_target)
    return public_target, pr_target


def main() -> None:
    parser = argparse.ArgumentParser(description="Mix SFT source JSONLs into code_sft_raw.jsonl")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--public-input", default=None)
    parser.add_argument("--pr-input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--public-ratio", type=float, default=None)
    parser.add_argument("--max-total", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    mix_cfg = config.get("data_mix", {})
    seed = int(mix_cfg.get("shuffle_seed", config.get("project", {}).get("seed", 42)))
    rng = random.Random(seed)
    public_ratio = (
        float(args.public_ratio)
        if args.public_ratio is not None
        else float(mix_cfg.get("public_ratio", 0.8))
    )
    public_ratio = max(0.0, min(1.0, public_ratio))
    max_total = args.max_total if args.max_total is not None else mix_cfg.get("max_total_samples")

    public_path = resolve_path(args.public_input or mix_cfg.get("public_output"))
    pr_path = resolve_path(args.pr_input or mix_cfg.get("pr_output"))
    output_path = resolve_path(args.output or mix_cfg.get("mixed_output") or config.get("data", {}).get("sft_input"))
    if output_path is None:
        raise ValueError("data_mix.mixed_output or data.sft_input must be configured")

    public_rows = load_optional(public_path)
    pr_rows = load_optional(pr_path)
    public_count, pr_count = compute_counts(len(public_rows), len(pr_rows), max_total, public_ratio)
    mixed = sample_rows(public_rows, public_count, rng) + sample_rows(pr_rows, pr_count, rng)

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in mixed:
        key = stable_key(row)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    rng.shuffle(deduped)

    write_jsonl(output_path, deduped)
    print("Mixed SFT sources")
    print(f"  public_input: {public_path} ({len(public_rows)} available, {public_count} sampled)")
    print(f"  pr_input: {pr_path} ({len(pr_rows)} available, {pr_count} sampled)")
    print(f"  output: {output_path} ({len(deduped)} samples)")


if __name__ == "__main__":
    main()
