#!/usr/bin/env python3
"""Direct-code LoRA SFT entrypoint."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

from simple_training_utils import load_config, read_jsonl, render_messages, resolve_path


def filter_kwargs(callable_obj: Any, kwargs: dict[str, Any], *, allow_var_keyword: bool = True) -> dict[str, Any]:
    params = inspect.signature(callable_obj).parameters
    if allow_var_keyword and any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
        return {key: value for key, value in kwargs.items() if value is not None}
    return {key: value for key, value in kwargs.items() if key in params and value is not None}


def make_lora_config(lora_cfg: dict):
    if not bool(lora_cfg.get("enabled", True)):
        return None
    from peft import LoraConfig

    return LoraConfig(
        r=int(lora_cfg.get("r", 32)),
        lora_alpha=int(lora_cfg.get("alpha", 64)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        target_modules=list(lora_cfg.get("target_modules", [])),
        task_type="CAUSAL_LM",
    )


def render_sft_records(records: list[dict[str, Any]], tokenizer) -> list[dict[str, Any]]:
    rendered: list[dict[str, Any]] = []
    for record in records:
        messages = record.get("messages")
        if not isinstance(messages, list):
            continue
        text = render_messages(tokenizer, messages, add_generation_prompt=False)
        row = dict(record)
        row["text"] = text
        rendered.append(row)
    return rendered


def save_metadata(output_dir: Path, config: dict, train_count: int, val_count: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "project": config.get("project", {}),
        "model": config.get("model", {}),
        "sft": config.get("sft", {}),
        "lora": config.get("lora", {}),
        "train_samples": train_count,
        "val_samples": val_count,
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train direct-code SFT with TRL SFTTrainer")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--train-data", default=None)
    parser.add_argument("--val-data", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    config = load_config(args.config)
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    sft_cfg = config.get("sft", {})
    output_dir = resolve_path(args.output_dir or sft_cfg.get("output_dir"))
    train_path = resolve_path(args.train_data or data_cfg.get("sft_train_output"))
    val_path = resolve_path(args.val_data or data_cfg.get("sft_val_output"))
    if output_dir is None:
        raise ValueError("sft.output_dir must be configured")
    if train_path is None or not train_path.exists():
        raise FileNotFoundError(f"SFT train JSONL not found: {train_path}")

    model_path = str(model_cfg.get("name_or_path"))
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_records = render_sft_records(read_jsonl(train_path), tokenizer)
    val_records = render_sft_records(read_jsonl(val_path), tokenizer) if val_path and val_path.exists() else []
    if not train_records:
        raise RuntimeError("No SFT training records are available.")

    train_dataset = Dataset.from_list(train_records)
    eval_dataset = Dataset.from_list(val_records) if val_records and bool(sft_cfg.get("do_eval", True)) else None

    dtype = None
    if sft_cfg.get("bf16", False):
        dtype = torch.bfloat16
    elif sft_cfg.get("fp16", False):
        dtype = torch.float16

    report_to = sft_cfg.get("report_to", [])
    if not report_to:
        report_to = "none"

    sft_kwargs = {
        "output_dir": str(output_dir),
        "run_name": str(config.get("project", {}).get("name", "direct_code_sft")),
        "seed": int(config.get("project", {}).get("seed", 42)),
        "model_init_kwargs": {
            "trust_remote_code": bool(model_cfg.get("trust_remote_code", True)),
            **({"dtype": dtype} if dtype is not None else {}),
        },
        "dataset_text_field": "text",
        "max_seq_length": int(sft_cfg.get("max_seq_length", model_cfg.get("max_length", 4096))),
        "max_length": int(sft_cfg.get("max_seq_length", model_cfg.get("max_length", 4096))),
        "per_device_train_batch_size": int(sft_cfg.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(sft_cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(sft_cfg.get("gradient_accumulation_steps", 8)),
        "learning_rate": float(sft_cfg.get("learning_rate", 1e-5)),
        "num_train_epochs": float(sft_cfg.get("num_train_epochs", 1)),
        "max_steps": int(sft_cfg.get("max_steps", -1)),
        "warmup_ratio": float(sft_cfg.get("warmup_ratio", 0.03)),
        "weight_decay": float(sft_cfg.get("weight_decay", 0.0)),
        "lr_scheduler_type": str(sft_cfg.get("lr_scheduler_type", "cosine")),
        "logging_steps": int(sft_cfg.get("logging_steps", 5)),
        "logging_first_step": True,
        "save_strategy": str(sft_cfg.get("save_strategy", "steps")),
        "save_steps": int(sft_cfg.get("save_steps", 100)),
        "save_total_limit": int(sft_cfg.get("save_total_limit", 2)),
        "report_to": report_to,
        "bf16": bool(sft_cfg.get("bf16", False)),
        "fp16": bool(sft_cfg.get("fp16", False)),
        "gradient_checkpointing": bool(sft_cfg.get("gradient_checkpointing", True)),
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "dataloader_num_workers": int(sft_cfg.get("dataloader_num_workers", 0)),
        "max_grad_norm": float(sft_cfg.get("max_grad_norm", 1.0)),
        "remove_unused_columns": False,
        "do_train": True,
        "do_eval": eval_dataset is not None,
        "eval_strategy": str(sft_cfg.get("eval_strategy", "steps" if eval_dataset is not None else "no")),
        "eval_steps": int(sft_cfg.get("eval_steps", 100)) if sft_cfg.get("eval_steps") else None,
    }
    sft_args = SFTConfig(**filter_kwargs(SFTConfig, sft_kwargs, allow_var_keyword=False))

    save_metadata(output_dir, config, len(train_records), len(val_records))
    trainer_kwargs = {
        "model": model_path,
        "args": sft_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
        "peft_config": make_lora_config(config.get("lora", {})),
    }
    trainer = SFTTrainer(**filter_kwargs(SFTTrainer.__init__, trainer_kwargs))
    print(f"Starting direct-code SFT from {model_path}")
    print(f"Train samples: {len(train_records)}; eval samples: {len(val_records)}")
    trainer.train()

    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved final SFT adapter to {final_dir}")


if __name__ == "__main__":
    main()
