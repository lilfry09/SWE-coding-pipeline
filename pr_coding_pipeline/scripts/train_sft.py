#!/usr/bin/env python3
"""Phase 3: SFT training script for Qwen2.5-7B on agent coding tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType


def load_agent_sft_data(path: str) -> list[dict]:
    """Load agent SFT data from JSONL."""
    data = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def format_conversation(messages: list[dict]) -> str:
    """Format messages into Qwen chat template."""
    formatted = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "tool" and msg.get("name"):
            content = f"[{msg['name']}]\n{content}"

        if role not in {"system", "user", "assistant", "tool"}:
            role = "user"
        formatted.append(f"<|im_start|>{role}\n{content}<|im_end|>")

    return "\n".join(formatted) + "\n"


def tokenize_with_loss_mask(
    examples: dict,
    tokenizer,
    max_length: int = 4096,
) -> dict:
    """Tokenize examples and apply loss masking."""

    input_ids_list = []
    labels_list = []
    attention_masks = []

    for messages in examples["messages"]:
        input_ids: list[int] = []
        labels: list[int] = []

        for message in messages:
            turn_text = format_conversation([message])
            tokenized = tokenizer(
                turn_text,
                truncation=False,
                padding=False,
                return_tensors=None,
                add_special_tokens=False,
            )
            turn_ids = tokenized["input_ids"]
            if not turn_ids:
                continue
            input_ids.extend(turn_ids)
            if bool(message.get("loss_mask", 0)):
                labels.extend(turn_ids)
            else:
                labels.extend([-100] * len(turn_ids))

        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            labels = labels[:max_length]

        input_ids_list.append(input_ids)
        labels_list.append(labels)
        attention_masks.append([1] * len(input_ids))

    return {
        "input_ids": input_ids_list,
        "labels": labels_list,
        "attention_mask": attention_masks,
    }


def prepare_dataset(data_path: str, tokenizer, max_length: int = 4096) -> Dataset:
    """Prepare dataset for training."""

    # Load data
    raw_data = load_agent_sft_data(data_path)

    # Convert to HuggingFace dataset
    dataset = Dataset.from_list(raw_data)

    # Tokenize
    tokenized_dataset = dataset.map(
        lambda x: tokenize_with_loss_mask(x, tokenizer, max_length),
        batched=True,
        remove_columns=dataset.column_names,
    )
    tokenized_dataset = tokenized_dataset.filter(
        lambda x: any(label != -100 for label in x["labels"])
    )

    return tokenized_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description="SFT training for Qwen2.5-7B on agent coding tasks")

    # Data arguments
    ap.add_argument("--train-data", required=True, help="Training data JSONL")
    ap.add_argument("--val-data", type=str, default="", help="Validation data JSONL")
    ap.add_argument("--max-length", type=int, default=4096, help="Max sequence length")

    # Model arguments
    ap.add_argument("--model-path", required=True, help="Path to base model")
    ap.add_argument("--output-dir", required=True, help="Output directory for checkpoints")

    # LoRA arguments
    ap.add_argument("--use-lora", action="store_true", help="Use LoRA for efficient training")
    ap.add_argument("--lora-r", type=int, default=64, help="LoRA rank")
    ap.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha")
    ap.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")

    # Training arguments
    ap.add_argument("--batch-size", type=int, default=4, help="Per-device batch size")
    ap.add_argument("--gradient-accumulation-steps", type=int, default=4, help="Gradient accumulation")
    ap.add_argument("--learning-rate", type=float, default=2e-5, help="Learning rate")
    ap.add_argument("--num-epochs", type=int, default=3, help="Number of epochs")
    ap.add_argument("--warmup-ratio", type=float, default=0.1, help="Warmup ratio")
    ap.add_argument("--save-steps", type=int, default=500, help="Save checkpoint every N steps")
    ap.add_argument("--logging-steps", type=int, default=10, help="Log every N steps")
    ap.add_argument("--bf16", action="store_true", help="Use bfloat16 training")
    ap.add_argument("--fp16", action="store_true", help="Use float16 training")

    args = ap.parse_args()

    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] Loading tokenizer from {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        padding_side="right",
    )

    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[info] Loading model from {args.model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else torch.float32),
        device_map="auto",
    )

    # Apply LoRA if requested
    if args.use_lora:
        print(f"[info] Applying LoRA with r={args.lora_r}, alpha={args.lora_alpha}")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # Prepare datasets
    print(f"[info] Preparing training dataset from {args.train_data}")
    train_dataset = prepare_dataset(args.train_data, tokenizer, args.max_length)

    val_dataset = None
    if args.val_data:
        print(f"[info] Preparing validation dataset from {args.val_data}")
        val_dataset = prepare_dataset(args.val_data, tokenizer, args.max_length)

    print(f"[info] Train samples: {len(train_dataset)}")
    if val_dataset:
        print(f"[info] Val samples: {len(val_dataset)}")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_epochs,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=True,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        evaluation_strategy="steps" if val_dataset else "no",
        eval_steps=args.save_steps if val_dataset else None,
        load_best_model_at_end=True if val_dataset else False,
        metric_for_best_model="eval_loss" if val_dataset else None,
        report_to=["tensorboard"],
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # Train
    print("[info] Starting training...")
    trainer.train()

    # Save final model
    final_output = output_dir / "final"
    print(f"[info] Saving final model to {final_output}")
    trainer.save_model(str(final_output))
    tokenizer.save_pretrained(str(final_output))

    print("[done] Training completed!")


if __name__ == "__main__":
    main()
