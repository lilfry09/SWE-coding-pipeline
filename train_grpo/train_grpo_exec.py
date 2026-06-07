#!/usr/bin/env python3
"""Executable-reward direct-code GRPO entrypoint."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from code_exec_reward import ExecutableCodeReward
from simple_training_utils import build_messages, load_config, read_jsonl, render_messages, resolve_path


def find_latest_checkpoint(output_dir: Path) -> Path | None:
    """Return the highest-numbered checkpoint directory under output_dir."""
    if not output_dir.exists():
        return None
    checkpoint_re = re.compile(r"^checkpoint-(\d+)$")
    candidates: list[tuple[int, Path]] = []
    for path in output_dir.iterdir():
        if not path.is_dir():
            continue
        match = checkpoint_re.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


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


def resolve_generation_settings(config: dict) -> dict:
    model_cfg = config.get("model", {})
    generation_cfg = deepcopy(config.get("generation", {}))
    max_completion_length = int(generation_cfg.get("max_completion_length", 1024))
    generation_cfg["max_completion_length"] = max_completion_length
    max_prompt_length = generation_cfg.get("max_prompt_length")
    if max_prompt_length is None and model_cfg.get("max_length") is not None:
        max_prompt_length = max(1, int(model_cfg["max_length"]) - max_completion_length)
    generation_cfg["max_prompt_length"] = int(max_prompt_length) if max_prompt_length is not None else None
    return generation_cfg


def prepare_prompt_records(
    records: list[dict[str, Any]],
    tokenizer,
    system_prompt: str,
    max_prompt_length: int | None,
    enable_thinking: bool | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    lengths: list[int] = []
    truncated_count = 0
    for record in records:
        rendered_prompt = render_messages(
            tokenizer,
            build_messages(system_prompt, str(record.get("prompt", ""))),
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        input_ids = tokenizer(rendered_prompt, add_special_tokens=False)["input_ids"]
        lengths.append(len(input_ids))
        updated = dict(record)
        updated["prompt"] = rendered_prompt
        if max_prompt_length is not None and len(input_ids) > max_prompt_length:
            updated["prompt"] = tokenizer.decode(
                input_ids[:max_prompt_length],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            truncated_count += 1
        prepared.append(updated)
    stats = {
        "count": len(prepared),
        "truncated_count": truncated_count,
        "max_prompt_length": max_prompt_length,
        "max_seen_length": max(lengths) if lengths else 0,
        "mean_seen_length": sum(lengths) / len(lengths) if lengths else 0,
        "enable_thinking": enable_thinking,
    }
    return prepared, stats


def build_grpo_config(config: dict, output_dir: Path) -> GRPOConfig:
    import torch
    from trl import GRPOConfig

    project_cfg = config.get("project", {})
    model_cfg = config.get("model", {})
    grpo_cfg = config.get("grpo", {})
    reward_cfg = config.get("reward", {})
    generation_cfg = resolve_generation_settings(config)

    dtype = None
    if grpo_cfg.get("bf16", False):
        dtype = torch.bfloat16
    elif grpo_cfg.get("fp16", False):
        dtype = torch.float16
    model_init_kwargs = {"trust_remote_code": bool(model_cfg.get("trust_remote_code", True))}
    if dtype is not None:
        model_init_kwargs["dtype"] = dtype

    report_to = grpo_cfg.get("report_to", [])
    if not report_to:
        report_to = "none"

    kwargs = {
        "output_dir": str(output_dir),
        "run_name": str(project_cfg.get("name", "direct_code_exec_grpo")),
        "project": "direct_code_exec_grpo",
        "seed": int(project_cfg.get("seed", 42)),
        "model_init_kwargs": model_init_kwargs,
        "per_device_train_batch_size": int(grpo_cfg.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(grpo_cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(grpo_cfg.get("gradient_accumulation_steps", 4)),
        "learning_rate": float(grpo_cfg.get("learning_rate", 5e-7)),
        "num_train_epochs": float(grpo_cfg.get("num_train_epochs", 1)),
        "max_steps": int(grpo_cfg.get("max_steps", -1)),
        "warmup_ratio": float(grpo_cfg.get("warmup_ratio", 0.0)),
        "weight_decay": float(grpo_cfg.get("weight_decay", 0.0)),
        "lr_scheduler_type": str(grpo_cfg.get("lr_scheduler_type", "cosine")),
        "logging_steps": int(grpo_cfg.get("logging_steps", 1)),
        "logging_first_step": True,
        "save_strategy": str(grpo_cfg.get("save_strategy", "steps")),
        "save_steps": int(grpo_cfg.get("save_steps", 50)),
        "save_total_limit": int(grpo_cfg.get("save_total_limit", 2)),
        "report_to": report_to,
        "bf16": bool(grpo_cfg.get("bf16", False)),
        "fp16": bool(grpo_cfg.get("fp16", False)),
        "gradient_checkpointing": bool(grpo_cfg.get("gradient_checkpointing", True)),
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "dataloader_num_workers": int(grpo_cfg.get("dataloader_num_workers", 0)),
        "max_grad_norm": float(grpo_cfg.get("max_grad_norm", 1.0)),
        "remove_unused_columns": False,
        "do_train": True,
        "do_eval": bool(grpo_cfg.get("do_eval", False)),
        "eval_strategy": str(grpo_cfg.get("eval_strategy", "no")),
        "eval_steps": int(grpo_cfg.get("eval_steps", 0)) if grpo_cfg.get("eval_steps") else None,
        "num_generations": int(generation_cfg.get("num_generations", 4)),
        "max_completion_length": int(generation_cfg.get("max_completion_length", 1024)),
        "temperature": float(generation_cfg.get("temperature", 0.8)),
        "top_p": float(generation_cfg.get("top_p", 0.95)),
        "top_k": int(generation_cfg.get("top_k", 0)),
        "generation_batch_size": (
            int(generation_cfg["generation_batch_size"])
            if generation_cfg.get("generation_batch_size") is not None
            else None
        ),
        "steps_per_generation": (
            int(generation_cfg["steps_per_generation"])
            if generation_cfg.get("steps_per_generation") is not None
            else None
        ),
        "use_vllm": bool(generation_cfg.get("use_vllm", False)),
        "beta": float(reward_cfg.get("beta", 0.02)),
        "loss_type": str(grpo_cfg.get("loss_type", "grpo")),
        "epsilon": float(grpo_cfg.get("epsilon", 0.2)),
        "num_iterations": int(grpo_cfg.get("num_iterations", 1)),
        "log_completions": bool(grpo_cfg.get("log_completions", True)),
        "num_completions_to_print": int(grpo_cfg.get("num_completions_to_print", 2)),
    }
    return GRPOConfig(**filter_kwargs(GRPOConfig, kwargs, allow_var_keyword=False))


def load_trainable_adapter(adapter_path: Path, trust_remote_code: bool, dtype):
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    peft_config = PeftConfig.from_pretrained(str(adapter_path))
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(adapter_path),
            trust_remote_code=trust_remote_code,
            padding_side="left",
        )
    except Exception as exc:
        print(f"Could not load tokenizer from adapter path {adapter_path}: {exc}")
        print(f"Falling back to base tokenizer: {peft_config.base_model_name_or_path}")
        tokenizer = AutoTokenizer.from_pretrained(
            peft_config.base_model_name_or_path,
            trust_remote_code=trust_remote_code,
            padding_side="left",
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        peft_config.base_model_name_or_path,
        trust_remote_code=trust_remote_code,
        torch_dtype=dtype,
        device_map=None,
    )
    model = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=True)
    return model, tokenizer


def save_metadata(output_dir: Path, config: dict, train_count: int, val_count: int, prompt_stats: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "project": config.get("project", {}),
        "model": config.get("model", {}),
        "grpo": config.get("grpo", {}),
        "generation": resolve_generation_settings(config),
        "reward": config.get("reward", {}),
        "lora": config.get("lora", {}),
        "train_samples": train_count,
        "val_samples": val_count,
        "prompt_stats": prompt_stats,
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def validate_grpo_batch_shape(config: dict) -> None:
    grpo_cfg = config.get("grpo", {})
    generation_cfg = resolve_generation_settings(config)
    per_device_batch = int(grpo_cfg.get("per_device_train_batch_size", 1))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    num_generations = int(generation_cfg.get("num_generations", 4))
    global_batch = per_device_batch * max(1, world_size)
    if global_batch % num_generations != 0:
        raise ValueError(
            "GRPO global train batch must be divisible by generation.num_generations. "
            f"Got per_device_train_batch_size={per_device_batch}, WORLD_SIZE={world_size}, "
            f"global_batch={global_batch}, num_generations={num_generations}. "
            "For 2xA800 with num_generations=4, use grpo.per_device_train_batch_size=2."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train direct-code executable-reward GRPO")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--train-data", default=None)
    parser.add_argument("--val-data", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Checkpoint path, 'latest', or unset to start normally.",
    )
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer
    from datasets import Dataset
    from trl import GRPOTrainer

    config = load_config(args.config)
    validate_grpo_batch_shape(config)
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    grpo_cfg = config.get("grpo", {})
    reward_cfg = config.get("reward", {})

    output_dir = resolve_path(args.output_dir or grpo_cfg.get("output_dir"))
    train_path = resolve_path(args.train_data or data_cfg.get("exec_train_output"))
    val_path = resolve_path(args.val_data or data_cfg.get("exec_val_output"))
    if output_dir is None:
        raise ValueError("grpo.output_dir must be configured")
    if train_path is None or not train_path.exists():
        raise FileNotFoundError(f"Executable GRPO train JSONL not found: {train_path}")

    dtype = torch.bfloat16 if grpo_cfg.get("bf16", False) else torch.float16 if grpo_cfg.get("fp16", False) else None
    trust_remote_code = bool(model_cfg.get("trust_remote_code", True))
    sft_adapter_path = resolve_path(grpo_cfg.get("sft_adapter_path"))
    reward_beta = float(reward_cfg.get("beta", 0.02))
    if (
        sft_adapter_path is not None
        and reward_beta > 0.0
        and not bool(grpo_cfg.get("allow_unverified_kl_reference", False))
    ):
        raise RuntimeError(
            "OPD-initialized GRPO with reward.beta > 0 is blocked unless the KL reference is explicitly verified. "
            "Use beta=0 for the sanitized OPD mainline, or add proper frozen-OPD reference support before running "
            "the beta>0 ablation."
        )
    use_adapter = sft_adapter_path is not None and (sft_adapter_path / "adapter_config.json").exists()

    if use_adapter:
        model, tokenizer = load_trainable_adapter(sft_adapter_path, trust_remote_code, dtype)
        model_for_trainer: Any = model
        peft_config = None
        print(f"Continuing GRPO from SFT adapter: {sft_adapter_path}")
    elif bool(grpo_cfg.get("allow_base_fallback", False)):
        model_path = str(model_cfg.get("name_or_path"))
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code, padding_side="left")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model_for_trainer = model_path
        peft_config = make_lora_config(config.get("lora", {}))
        print(f"SFT adapter not found; falling back to base model: {model_path}")
    else:
        raise FileNotFoundError(f"SFT adapter not found: {sft_adapter_path}")

    generation_cfg = resolve_generation_settings(config)
    enable_thinking = model_cfg.get("enable_thinking")
    train_records, train_stats = prepare_prompt_records(
        read_jsonl(train_path),
        tokenizer,
        str(model_cfg.get("system_prompt", "")).strip(),
        generation_cfg.get("max_prompt_length"),
        enable_thinking=enable_thinking if enable_thinking is None else bool(enable_thinking),
    )
    val_records = read_jsonl(val_path) if val_path and val_path.exists() else []
    val_records, val_stats = prepare_prompt_records(
        val_records,
        tokenizer,
        str(model_cfg.get("system_prompt", "")).strip(),
        generation_cfg.get("max_prompt_length"),
        enable_thinking=enable_thinking if enable_thinking is None else bool(enable_thinking),
    )
    if not train_records:
        raise RuntimeError("No executable GRPO training records are available.")

    train_dataset = Dataset.from_list(train_records)
    eval_dataset = Dataset.from_list(val_records) if val_records and bool(grpo_cfg.get("do_eval", False)) else None
    reward = ExecutableCodeReward(
        timeout_seconds=float(reward_cfg.get("timeout_seconds", 3.0)),
        max_code_chars=int(reward_cfg.get("max_code_chars", 20000)),
        defensive_check_penalty=float(reward_cfg.get("defensive_check_penalty", 0.0)),
        max_defensive_penalty=float(reward_cfg.get("max_defensive_penalty", 0.0)),
        gate_defensive_penalty_by_prompt=bool(reward_cfg.get("gate_defensive_penalty_by_prompt", False)),
        top_level_statement_penalty=float(reward_cfg.get("top_level_statement_penalty", 0.0)),
        markdown_penalty=float(reward_cfg.get("markdown_penalty", 0.0)),
        explanation_penalty=float(reward_cfg.get("explanation_penalty", 0.0)),
        verbose=bool(reward_cfg.get("verbose", False)),
    )
    grpo_args = build_grpo_config(config, output_dir)
    save_metadata(output_dir, config, len(train_records), len(val_records), {"train": train_stats, "val": val_stats})

    trainer_kwargs = {
        "model": model_for_trainer,
        "reward_funcs": reward.score_batch,
        "args": grpo_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
        "peft_config": peft_config,
    }
    trainer = GRPOTrainer(**filter_kwargs(GRPOTrainer.__init__, trainer_kwargs))
    print("Starting executable-reward GRPO...")
    print(f"Train samples: {len(train_records)}; val samples: {len(val_records)}")
    resume_from_checkpoint = None
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint == "latest":
            latest = find_latest_checkpoint(output_dir)
            if latest is None:
                print(f"No checkpoint found under {output_dir}; starting normally")
            else:
                resume_from_checkpoint = str(latest)
        else:
            resume_from_checkpoint = str(resolve_path(args.resume_from_checkpoint))
        if resume_from_checkpoint:
            print(f"Resuming GRPO from checkpoint: {resume_from_checkpoint}")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved final executable GRPO adapter to {final_dir}")


if __name__ == "__main__":
    main()
