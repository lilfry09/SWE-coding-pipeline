#!/usr/bin/env python3
"""Phase 2 orchestrator: checkout -> dual execution -> F2P filter -> agent SFT format."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_step(name: str, cmd: list[str], check: bool = True) -> bool:
    """Run a pipeline step with logging."""
    print(f"\n{'='*60}")
    print(f"[Phase 2] {name}")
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
        description="Run Phase 2: checkout -> dual execution -> F2P filter -> agent SFT"
    )
    ap.add_argument("--input", required=True, help="Input JSONL from Phase 1 (scored patch pairs)")
    ap.add_argument("--output-dir", required=True, help="Output directory for Phase 2 results")
    ap.add_argument("--workspace-root", required=True, help="Root directory for task workspaces")
    ap.add_argument("--cache-dir", required=True, help="Directory for cached repo clones")
    ap.add_argument("--bundle-dir", required=True, help="Directory for eval bundles")
    ap.add_argument("--max-tasks", type=int, default=0, help="Max tasks to process (0=all)")
    ap.add_argument("--timeout-sec", type=int, default=300, help="Timeout per execution")
    ap.add_argument("--llm-review", action="store_true", help="Enable LLM anti-cheat review")
    ap.add_argument("--judge-model", type=str, default="", help="Judge model for LLM review")
    ap.add_argument("--base-url", type=str, default="", help="Base URL for judge model")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define intermediate file paths
    checkout_output = output_dir / "01_checkout.jsonl"
    exec_output = output_dir / "02_dual_exec.jsonl"
    verified_output = output_dir / "03_verified.jsonl"
    audit_output = output_dir / "03_audit.jsonl"
    context_output = output_dir / "04_context.jsonl"
    sft_output = output_dir / "05_agent_sft.jsonl"

    # Step 1: Checkout repos to buggy/fixed states
    run_step(
        "Step 1: Checkout repos",
        [
            sys.executable,
            "scripts/checkout_repos.py",
            "--input", args.input,
            "--output", str(checkout_output),
            "--workspace-root", args.workspace_root,
            "--cache-dir", args.cache_dir,
            "--max-tasks", str(args.max_tasks),
        ],
    )

    # Step 2: Generate eval bundles and run dual execution
    run_step(
        "Step 2: Dual execution",
        [
            sys.executable,
            "scripts/run_dual_exec.py",
            "--input", str(checkout_output),
            "--output", str(exec_output),
            "--bundle-dir", args.bundle_dir,
            "--workspace-root", args.workspace_root,
            "--timeout-sec", str(args.timeout_sec),
            "--execute",
        ],
    )

    # Step 3: F2P filter + anti-cheat
    filter_cmd = [
        sys.executable,
        "scripts/filter_verified_tasks.py",
        "--input", str(exec_output),
        "--output", str(verified_output),
        "--audit-output", str(audit_output),
    ]

    if args.llm_review:
        if not args.judge_model or not args.base_url:
            print("[WARN] --llm-review requires --judge-model and --base-url")
        else:
            filter_cmd.extend([
                "--llm-review",
                "--model", args.judge_model,
                "--base-url", args.base_url,
            ])

    run_step("Step 3: F2P filter + anti-cheat", filter_cmd)

    # Step 4: Build repo-level context and verified trajectory evidence.
    run_step(
        "Step 4: Build repo context + evidence",
        [
            sys.executable,
            "scripts/build_context.py",
            "--input", str(verified_output),
            "--output", str(context_output),
        ],
    )

    # Step 5: Build agent SFT format
    run_step(
        "Step 5: Build agent SFT format",
        [
            sys.executable,
            "scripts/build_agent_sft.py",
            "--input", str(context_output),
            "--output", str(sft_output),
        ],
    )

    # Print summary
    print(f"\n{'='*60}")
    print("[Phase 2 Complete]")
    print(f"{'='*60}")

    for label, path in [
        ("Checkout results", checkout_output),
        ("Execution results", exec_output),
        ("Verified tasks", verified_output),
        ("Audit log", audit_output),
        ("Context data", context_output),
        ("Agent SFT data", sft_output),
    ]:
        if path.exists():
            count = sum(1 for _ in open(path))
            print(f"{label:20s}: {count:4d} samples -> {path}")

    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
