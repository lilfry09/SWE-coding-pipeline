#!/usr/bin/env python3
"""Prepare executable direct-code GRPO tasks from custom JSONL or EvalPlus data."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from simple_training_utils import load_config, normalize_test_list, resolve_path, split_train_val, write_jsonl


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_prompt(
    *,
    prompt: str,
    entry_point: str | None,
    public_tests: list[str],
) -> str:
    lines = [
        "Solve the following Python programming task.",
        "Return only a complete Python solution.",
        "",
        "Task:",
        prompt.strip(),
    ]
    if entry_point:
        lines.extend(["", f"Required entry point: `{entry_point}`"])
    if public_tests:
        lines.extend(["", "Visible tests:"])
        lines.extend(public_tests)
    return "\n".join(lines).strip()


def normalize_custom_row(row: dict[str, Any]) -> dict[str, Any] | None:
    prompt = str(row.get("prompt") or row.get("question") or row.get("instruction") or "").strip()
    if not prompt:
        return None
    public_tests = normalize_test_list(row.get("public_tests") or row.get("tests") or row.get("assertion"))
    plus_tests = normalize_test_list(row.get("plus_tests") or row.get("hidden_tests"))
    entry_point = str(row.get("entry_point") or "").strip() or None
    fallback_id = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
    task_id = str(row.get("task_id") or row.get("id") or f"custom_{fallback_id}").strip()
    return {
        "task_id": task_id,
        "prompt": build_prompt(prompt=prompt, entry_point=entry_point, public_tests=public_tests),
        "entry_point": entry_point,
        "public_tests": public_tests,
        "plus_tests": plus_tests,
        "source": row.get("source") or "custom-jsonl",
    }


def load_custom_tasks(path: Path) -> list[dict[str, Any]]:
    return [task for row in read_jsonl(path) if (task := normalize_custom_row(row))]


def _assertions_from_value(value: Any) -> list[str]:
    if isinstance(value, list):
        tests = []
        for item in value:
            tests.extend(_assertions_from_value(item))
        return tests
    return normalize_test_list(value)


def _call_args(value: Any) -> list[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _compute_expected(canonical_solution: str, entry_point: str, args: list[Any]) -> Any:
    namespace: dict[str, Any] = {}
    exec(compile(canonical_solution, "<canonical_solution>", "exec"), namespace)
    return namespace[entry_point](*args)


def _repr_python(value: Any) -> str:
    return repr(value)


def _build_generated_tests(
    *,
    canonical_solution: str,
    entry_point: str | None,
    inputs: Any,
    max_tests: int,
) -> list[str]:
    if not entry_point or not canonical_solution or not isinstance(inputs, list):
        return []
    tests: list[str] = []
    for raw_args in inputs[:max_tests]:
        args = _call_args(raw_args)
        try:
            expected = _compute_expected(canonical_solution, entry_point, args)
        except Exception:
            continue
        args_text = ", ".join(_repr_python(arg) for arg in args)
        if len(args) == 1:
            args_text = _repr_python(args[0])
        tests.append(f"assert {entry_point}({args_text}) == {_repr_python(expected)}")
    return tests


def load_evalplus_tasks(dataset: str, *, limit: int | None = None, max_plus_tests: int = 20) -> list[dict[str, Any]]:
    try:
        from evalplus.data import get_human_eval_plus, get_mbpp_plus
    except Exception as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError("evalplus is required for --source evalplus") from exc

    if dataset == "humaneval":
        raw = list(get_human_eval_plus().values())
    elif dataset == "mbpp":
        raw = list(get_mbpp_plus().values())
    else:
        raise ValueError(f"Unsupported EvalPlus dataset: {dataset}")

    tasks: list[dict[str, Any]] = []
    for item in raw[:limit]:
        task_id = str(item.get("task_id"))
        entry_point = str(item.get("entry_point") or "").strip() or None
        prompt = str(item.get("prompt") or "").strip()
        public_tests = _assertions_from_value(item.get("assertion") or item.get("contract"))
        plus_tests = _build_generated_tests(
            canonical_solution=str(item.get("canonical_solution") or ""),
            entry_point=entry_point,
            inputs=item.get("plus_input"),
            max_tests=max_plus_tests,
        )
        tasks.append(
            {
                "task_id": task_id,
                "prompt": build_prompt(prompt=prompt, entry_point=entry_point, public_tests=public_tests),
                "entry_point": entry_point,
                "public_tests": public_tests,
                "plus_tests": plus_tests,
                "source": f"evalplus:{dataset}",
            }
        )
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare executable direct-code GRPO data")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--source", choices=["custom-jsonl", "evalplus"], default="custom-jsonl")
    parser.add_argument("--dataset", choices=["humaneval", "mbpp"], default="mbpp")
    parser.add_argument("--input", default=None)
    parser.add_argument("--train-output", default=None)
    parser.add_argument("--val-output", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--max-plus-tests", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config.get("data", {})
    seed = int(data_cfg.get("shuffle_seed", config.get("project", {}).get("seed", 42)))
    limit = args.limit if args.limit is not None else data_cfg.get("max_exec_samples")
    max_plus_tests = (
        args.max_plus_tests
        if args.max_plus_tests is not None
        else int(data_cfg.get("max_evalplus_plus_tests", 20))
    )
    val_ratio = args.val_ratio if args.val_ratio is not None else float(data_cfg.get("val_ratio", 0.05))

    if args.source == "custom-jsonl":
        input_path = resolve_path(args.input or data_cfg.get("exec_input"))
        if input_path is None or not input_path.exists():
            raise FileNotFoundError(f"Executable GRPO input JSONL not found: {input_path}")
        tasks = load_custom_tasks(input_path)
    else:
        tasks = load_evalplus_tasks(
            args.dataset,
            limit=int(limit) if limit else None,
            max_plus_tests=max_plus_tests,
        )

    tasks = sorted(tasks, key=lambda item: str(item.get("task_id", "")))
    random.Random(seed).shuffle(tasks)
    if limit and args.source != "evalplus":
        tasks = tasks[: int(limit)]

    train_output = resolve_path(args.train_output or data_cfg.get("exec_train_output"))
    val_output = resolve_path(args.val_output or data_cfg.get("exec_val_output"))
    if train_output is None or val_output is None:
        raise ValueError("Executable GRPO train/val output paths must be configured")

    train_records, val_records = split_train_val(tasks, seed=seed, val_ratio=val_ratio)
    write_jsonl(train_output, train_records)
    write_jsonl(val_output, val_records)

    print("Prepared executable GRPO data")
    print(f"  source: {args.source}")
    print(f"  dataset: {args.dataset if args.source == 'evalplus' else 'custom'}")
    print(f"  train_output: {train_output} ({len(train_records)} samples)")
    print(f"  val_output: {val_output} ({len(val_records)} samples)")
    print(f"  kept_total: {len(tasks)}")


if __name__ == "__main__":
    main()
