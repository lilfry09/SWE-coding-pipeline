#!/usr/bin/env python3
"""Normalize public/custom code-instruction JSONL into SFT raw JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from simple_training_utils import load_config, resolve_path, write_jsonl


PROMPT_FIELDS = ("instruction", "prompt", "question", "problem", "problem_statement", "description")
RESPONSE_FIELDS = (
    "output",
    "response",
    "answer",
    "solution",
    "canonical_solution",
    "code",
    "completion",
    "final_answer",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def coerce_solution(value: Any) -> str:
    """Extract one supervised answer from common dataset solution shapes."""
    if value is None:
        return ""
    if isinstance(value, list):
        for item in value:
            text = coerce_solution(item)
            if text:
                return text
        return ""
    if isinstance(value, dict):
        for key in ("solution", "code", "answer", "text", "content"):
            text = coerce_solution(value.get(key))
            if text:
                return text
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if text.startswith("["):
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, list):
            return coerce_solution(loaded)
    return text


def first_text(row: dict[str, Any], fields: tuple[str, ...]) -> str:
    for field in fields:
        value = row.get(field)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def build_prompt(row: dict[str, Any]) -> str:
    prompt = first_text(row, PROMPT_FIELDS)
    input_text = str(row.get("input") or "").strip()
    starter_code = str(row.get("starter_code") or "").strip()
    parts = [prompt]
    if input_text:
        parts.extend(["Input:", input_text])
    if starter_code:
        parts.extend(["Starter code:", starter_code])
    return "\n\n".join(part for part in parts if part).strip()


def build_response(row: dict[str, Any]) -> str:
    for field in RESPONSE_FIELDS:
        response = coerce_solution(row.get(field))
        if response:
            return response
    return coerce_solution(row.get("solutions"))


def stable_id(prompt: str, response: str) -> str:
    digest = hashlib.sha256(f"{prompt}\n---\n{response}".encode("utf-8")).hexdigest()[:16]
    return f"public_{digest}"


def normalize_row(row: dict[str, Any], source_name: str) -> dict[str, Any] | None:
    prompt = build_prompt(row)
    response = build_response(row)
    if not prompt or not response:
        return None
    task_id = str(row.get("task_id") or row.get("id") or row.get("name") or stable_id(prompt, response))
    return {
        "instruction": prompt,
        "input": "",
        "output": response,
        "source": str(row.get("source") or source_name),
        "task_id": task_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public/custom code SFT raw JSONL")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--input", action="append", default=None, help="Input JSONL path; may be repeated")
    parser.add_argument("--output", default=None)
    parser.add_argument("--source-name", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    mix_cfg = config.get("data_mix", {})
    seed = int(mix_cfg.get("shuffle_seed", config.get("project", {}).get("seed", 42)))
    configured_inputs = mix_cfg.get("public_inputs") or []
    input_values = args.input if args.input is not None else configured_inputs
    if isinstance(input_values, str):
        input_values = [input_values]
    input_paths = [resolve_path(value) for value in input_values]
    input_paths = [path for path in input_paths if path is not None]
    if not input_paths:
        raise ValueError("No public code input JSONL paths were provided")
    missing = [str(path) for path in input_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Public code input JSONL not found: {missing}")

    limit = args.limit if args.limit is not None else mix_cfg.get("max_public_samples")
    rows: list[dict[str, Any]] = []
    skipped = 0
    for input_path in input_paths:
        source_name = args.source_name or input_path.stem
        for raw in read_jsonl(input_path):
            normalized = normalize_row(raw, source_name)
            if normalized is None:
                skipped += 1
                continue
            rows.append(normalized)

    rows = sorted(rows, key=lambda item: str(item.get("task_id", "")))
    random.Random(seed).shuffle(rows)
    if limit:
        rows = rows[: int(limit)]

    output_path = resolve_path(args.output or mix_cfg.get("public_output"))
    if output_path is None:
        raise ValueError("data_mix.public_output must be configured")
    write_jsonl(output_path, rows)
    print("Prepared public code SFT source")
    print(f"  inputs: {len(input_paths)}")
    print(f"  output: {output_path} ({len(rows)} samples)")
    print(f"  skipped: {skipped}")


if __name__ == "__main__":
    main()
