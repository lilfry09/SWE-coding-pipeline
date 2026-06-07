#!/usr/bin/env python3
"""Phase 3: Difficulty-based curation and training orchestrator."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_step(name: str, cmd: list[str], check: bool = True) -> bool:
    """Run a pipeline step with logging."""
    print(f"\n{'='*60}")
    print(f"[Phase 3] {name}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        print(f"\n[ERROR] {name} failed with exit code {result.returncode}")
        if check:
            sys.exit(1)
        return False

    print(f"\n[OK] {name} completed successfully")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run Phase 3: difficulty curation -> SFT training -> evaluation"
    )

    # Input/output
    ap.add_argument("--input", required=True, help="Input JSONL from Phase 2 (agent SFT data)")
    ap.add_argument("--output-dir", required=True, help="Output directory for Phase 3 results")
    ap.add_argument("--model-path", required=True, help="Path to base model (Qwen2.5-7B)")
    ap.add_argument(
        "--rollout-results",
        type=str,
        default="",
        help="Rollout results JSONL used for Day 9 difficulty curation",
    )

    # Difficulty curation (optional, if you want to filter by rollout)
    ap.add_argument("--skip-curation", action="store_true", help="Skip difficulty curation step")
    ap.add_argument("--min-pass-rate", type=float, default=0.3, help="Min pass rate for curation")
    ap.add_argument("--max-pass-rate", type=float, default=0.7, help="Max pass rate for curation")
    ap.add_argument("--min-attempts", type=int, default=2, help="Min rollout attempts for curation")

    # Training arguments
    ap.add_argument("--use-lora", action="store_true", help="Use LoRA for training")
    ap.add_argument("--lora-r", type=int, default=64, help="LoRA rank")
    ap.add_argument("--batch-size", type=int, default=4, help="Training batch size")
    ap.add_argument("--gradient-accumulation-steps", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--num-epochs", type=int, default=3)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--bf16", action="store_true", help="Use bfloat16")
    ap.add_argument("--fp16", action="store_true", help="Use float16")

    # Validation split
    ap.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")

    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define file paths
    curated_rollout_output = output_dir / "01_curated_rollouts.jsonl"
    curated_summary_output = output_dir / "01_curated_summary.jsonl"
    curated_output = output_dir / "01_curated.jsonl"
    train_output = output_dir / "02_train.jsonl"
    val_output = output_dir / "02_val.jsonl"
    checkpoint_dir = output_dir / "checkpoints"

    # Step 1: Difficulty curation (optional)
    if args.skip_curation:
        curated_output = Path(args.input)
    else:
        if not args.rollout_results:
            ap.error("--rollout-results is required unless --skip-curation is set")

        run_step(
            "Step 1: Difficulty curation",
            [
                sys.executable,
                "scripts/curate_by_difficulty.py",
                "--input", args.rollout_results,
                "--output", str(curated_rollout_output),
                "--summary-output", str(curated_summary_output),
                "--min-pass-rate", str(args.min_pass_rate),
                "--max-pass-rate", str(args.max_pass_rate),
                "--min-attempts", str(args.min_attempts),
            ],
        )

        curated_ids = set()
        with open(curated_rollout_output, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("id"):
                    curated_ids.add(str(row["id"]))

        with open(args.input, encoding="utf-8") as src, open(curated_output, "w", encoding="utf-8") as dst:
            for line in src:
                if not line.strip():
                    continue
                row = json.loads(line)
                if str(row.get("id", "")) in curated_ids:
                    dst.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(f"[info] Curated task ids: {len(curated_ids)}")

    # Step 2: Split train/val
    print(f"\n{'='*60}")
    print("[Phase 3] Splitting train/val")
    print(f"{'='*60}")

    data = []
    with open(curated_output, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    if not data:
        print("[ERROR] No training samples available after curation/filtering")
        sys.exit(1)

    total = len(data)
    val_size = int(total * args.val_ratio)
    train_size = total - val_size

    train_data = data[:train_size]
    val_data = data[train_size:]

    with open(train_output, "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(val_output, "w", encoding="utf-8") as f:
        for item in val_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Train samples: {train_size}")
    print(f"Val samples: {val_size}")

    # Step 3: SFT Training
    train_cmd = [
        sys.executable,
        "scripts/train_sft.py",
        "--train-data", str(train_output),
        "--model-path", args.model_path,
        "--output-dir", str(checkpoint_dir),
        "--max-length", str(args.max_length),
        "--batch-size", str(args.batch_size),
        "--gradient-accumulation-steps", str(args.gradient_accumulation_steps),
        "--learning-rate", str(args.learning_rate),
        "--num-epochs", str(args.num_epochs),
    ]

    if val_size > 0:
        train_cmd.extend(["--val-data", str(val_output)])

    if args.use_lora:
        train_cmd.extend([
            "--use-lora",
            "--lora-r", str(args.lora_r),
        ])

    if args.bf16:
        train_cmd.append("--bf16")
    elif args.fp16:
        train_cmd.append("--fp16")

    run_step("Step 3: SFT Training", train_cmd)

    # Print summary
    print(f"\n{'='*60}")
    print("[Phase 3 Complete]")
    print(f"{'='*60}")
    print(f"Training data: {train_size} samples -> {train_output}")
    print(f"Validation data: {val_size} samples -> {val_output}")
    print(f"Model checkpoints: {checkpoint_dir}")
    print(f"Final model: {checkpoint_dir / 'final'}")


if __name__ == "__main__":
    main()
