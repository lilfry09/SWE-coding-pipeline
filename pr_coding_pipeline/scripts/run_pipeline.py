#!/usr/bin/env python3
"""Run the repo-level PR coding data pipeline end to end."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path) -> None:
    print(f"\n[RUN] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run PR Agent Coding Pipeline")
    ap.add_argument("--config", type=str, default="configs/pipeline.local.json")
    ap.add_argument("--skip-phase1", action="store_true")
    ap.add_argument("--skip-phase2", action="store_true")
    ap.add_argument("--phase2-input", type=str, default="")
    ap.add_argument("--phase2-output-dir", type=str, default="data/phase2_output")
    ap.add_argument("--workspace-root", type=str, default="data/workspaces")
    ap.add_argument("--cache-dir", type=str, default="data/repo_cache")
    ap.add_argument("--bundle-dir", type=str, default="data/eval_bundles")
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--timeout-sec", type=int, default=300)
    ap.add_argument("--llm-review", action="store_true")
    ap.add_argument("--judge-model", type=str, default="")
    ap.add_argument("--base-url", type=str, default="")
    args = ap.parse_args()

    base = Path(__file__).resolve().parents[1]
    cfg_path = base / args.config
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    if not args.skip_phase1:
        run([sys.executable, "scripts/run_phase1.py", "--config", args.config], base)

    if args.skip_phase2:
        print("\n=== Pipeline Complete: Phase 2 skipped ===")
        return

    phase2_input = (
        args.phase2_input
        or cfg.get("scored_kept_output")
        or cfg.get("scored_output")
        or "data/processed/scored_kept.jsonl"
    )
    phase2_cmd = [
        sys.executable,
        "scripts/run_phase2.py",
        "--input",
        phase2_input,
        "--output-dir",
        args.phase2_output_dir,
        "--workspace-root",
        args.workspace_root,
        "--cache-dir",
        args.cache_dir,
        "--bundle-dir",
        args.bundle_dir,
        "--max-tasks",
        str(args.max_tasks),
        "--timeout-sec",
        str(args.timeout_sec),
    ]
    if args.llm_review:
        phase2_cmd.append("--llm-review")
    if args.judge_model:
        phase2_cmd.extend(["--judge-model", args.judge_model])
    if args.base_url:
        phase2_cmd.extend(["--base-url", args.base_url])
    run(phase2_cmd, base)

    print("\n=== Pipeline Complete ===")
    print(f"Phase 2 outputs: {base / args.phase2_output_dir}")


if __name__ == "__main__":
    main()
