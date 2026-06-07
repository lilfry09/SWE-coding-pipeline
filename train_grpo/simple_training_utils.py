#!/usr/bin/env python3
"""Shared helpers for the direct-code SFT/GRPO training pipeline."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "config_code_sft_grpo.yaml"


def resolve_path(path_str: str | None, base_dir: Path | None = None) -> Path | None:
    """Resolve a config path relative to the project directory."""
    if path_str is None:
        return None
    path = Path(path_str)
    if path.is_absolute():
        return path
    root = base_dir or SCRIPT_DIR
    return (root / path).resolve()


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load the single active YAML config."""
    path = resolve_path(str(config_path), SCRIPT_DIR) if config_path else DEFAULT_CONFIG_PATH
    if path is None or not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path or DEFAULT_CONFIG_PATH}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid config format in {path}")
    return config


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL records from disk."""
    records: list[dict[str, Any]] = []
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    """Write JSONL records to disk."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_test_list(value: Any) -> list[str]:
    """Normalize test metadata into a list of strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        if value.startswith("["):
            try:
                loaded = json.loads(value)
            except json.JSONDecodeError:
                loaded = None
            if isinstance(loaded, list):
                return [str(item) for item in loaded if str(item).strip()]
        return [value]
    return [str(value)]


def build_messages(system_prompt: str, prompt: str, response: str | None = None) -> list[dict[str, str]]:
    """Create chat messages for tokenizer chat templates."""
    # 统一 SFT、GRPO、EvalPlus 的消息格式，避免训练和评测使用不同 prompt 协议。
    messages = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": prompt.strip()})
    if response is not None:
        messages.append({"role": "assistant", "content": response.rstrip()})
    return messages


def render_messages(
    tokenizer,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
    enable_thinking: bool | None = None,
) -> str:
    """Render chat messages with tokenizer chat template if available."""
    chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template:
        # Qwen3 chat template 支持 enable_thinking。评测 direct-code 时可以显式关掉，
        # 避免生成 <think> 影响速度和代码抽取。
        kwargs = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        try:
            return tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            # 兼容不支持 enable_thinking 的 tokenizer，保证旧模型仍能复用同一工具函数。
            kwargs.pop("enable_thinking", None)
            return tokenizer.apply_chat_template(messages, **kwargs)

    rendered: list[str] = []
    # 没有内置 chat_template 时，退回 ChatML 风格字符串。
    for message in messages:
        rendered.append(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>")
    if add_generation_prompt:
        rendered.append("<|im_start|>assistant\n")
    return "\n".join(rendered)


def split_train_val(
    records: list[dict[str, Any]],
    *,
    seed: int,
    val_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create a deterministic shuffled train/val split."""
    if not records:
        return [], []

    sorted_records = sorted(records, key=lambda item: str(item.get("instance_id", "")))
    rng = random.Random(seed)
    rng.shuffle(sorted_records)

    val_size = int(len(sorted_records) * val_ratio)
    if val_ratio > 0 and val_size == 0 and len(sorted_records) > 1:
        val_size = 1
    if val_size >= len(sorted_records):
        val_size = max(0, len(sorted_records) - 1)

    val_records = sorted_records[:val_size]
    train_records = sorted_records[val_size:]
    return train_records, val_records
