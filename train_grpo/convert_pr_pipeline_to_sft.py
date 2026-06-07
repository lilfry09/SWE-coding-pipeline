#!/usr/bin/env python3
"""Convert pr_coding_pipeline JSONL artifacts into auxiliary SFT raw JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from simple_training_utils import load_config, resolve_path, write_jsonl


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def render_patch_rows(title: str, rows: Any) -> str:
    if not isinstance(rows, list):
        return ""
    parts: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        filename = safe_text(row.get("filename"))
        patch = safe_text(row.get("patch"))
        if filename and patch:
            parts.append(f"### {title}: {filename}\n{patch}")
    return "\n\n".join(parts)


def stable_id(row: dict[str, Any]) -> str:
    key = safe_text(row.get("id")) or json.dumps(row, sort_keys=True, ensure_ascii=False)[:1000]
    return "pr_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def build_instruction(row: dict[str, Any], include_test_patch: bool) -> str:
    parts = [
        "You are given a real pull-request bug-fix task. Produce the minimal code change that fixes the issue.",
        "",
        f"Repository: {safe_text(row.get('repo'))}",
        f"PR: {safe_text(row.get('pr_number'))}",
        "",
        "Task:",
        safe_text(row.get("instruction") or row.get("title")),
    ]
    issue = safe_text(row.get("issue_text") or row.get("body"))
    if issue:
        parts.extend(["", "Issue / PR context:", issue])
    if include_test_patch:
        test_patch = render_patch_rows("REFERENCE_TEST_PATCH", row.get("test_patch"))
        if test_patch:
            parts.extend(["", "Reference tests that describe expected behavior:", test_patch])
    return "\n".join(part for part in parts if part is not None).strip()


def build_output(row: dict[str, Any]) -> str:
    fix_patch = render_patch_rows("FIX_PATCH", row.get("fix_patch"))
    if fix_patch:
        return fix_patch
    return safe_text(row.get("completion") or row.get("output") or row.get("response"))


def normalize_row(row: dict[str, Any], include_test_patch: bool) -> dict[str, Any] | None:
    instruction = build_instruction(row, include_test_patch)
    output = build_output(row)
    if not instruction or not output:
        return None
    return {
        "instruction": instruction,
        "input": "",
        "output": output,
        "source": "pr_coding_pipeline",
        "task_id": safe_text(row.get("id")) or stable_id(row),
        "meta": {
            "repo": row.get("repo"),
            "pr_number": row.get("pr_number"),
            "score": row.get("score"),
            "verification": row.get("verification"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PR pipeline artifacts into SFT raw JSONL")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-test-patch", action="store_true", default=True)
    parser.add_argument("--no-test-patch", dest="include_test_patch", action="store_false")
    args = parser.parse_args()

    config = load_config(args.config)
    mix_cfg = config.get("data_mix", {})
    seed = int(mix_cfg.get("shuffle_seed", config.get("project", {}).get("seed", 42)))
    input_path = resolve_path(args.input or mix_cfg.get("pr_input"))
    output_path = resolve_path(args.output or mix_cfg.get("pr_output"))
    if input_path is None or not input_path.exists():
        raise FileNotFoundError(f"PR pipeline input JSONL not found: {input_path}")
    if output_path is None:
        raise ValueError("data_mix.pr_output must be configured")

    limit = args.limit if args.limit is not None else mix_cfg.get("max_pr_samples")
    rows: list[dict[str, Any]] = []
    skipped = 0
    for raw in read_jsonl(input_path):
        normalized = normalize_row(raw, args.include_test_patch)
        if normalized is None:
            skipped += 1
            continue
        rows.append(normalized)

    rows = sorted(rows, key=lambda item: str(item.get("task_id", "")))
    random.Random(seed).shuffle(rows)
    if limit:
        rows = rows[: int(limit)]

    write_jsonl(output_path, rows)
    print("Prepared PR pipeline SFT source")
    print(f"  input: {input_path}")
    print(f"  output: {output_path} ({len(rows)} samples)")
    print(f"  skipped: {skipped}")


if __name__ == "__main__":
    main()
