#!/usr/bin/env python3
"""Run Phase 1 end-to-end using local config."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path) -> None:
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run phase1 pipeline")
    ap.add_argument("--config", type=str, default="configs/pipeline.local.json")
    args = ap.parse_args()

    if not os.environ.get("GITHUB_TOKEN", "").strip():
        raise EnvironmentError("GITHUB_TOKEN is required")

    base = Path(__file__).resolve().parents[1]
    cfg_path = base / args.config
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    start_date = cfg["start_date"]
    end_date = cfg["end_date"]
    target_pr_count = int(cfg.get("target_pr_count", 500))
    min_stars = int(cfg.get("min_stars", 1000))
    max_repos = int(cfg.get("max_repos", 80))
    active_within_days = int(cfg.get("active_within_days", 730))
    if target_pr_count <= 0:
        raise ValueError("target_pr_count must be > 0")

    repos_file = str(base / "configs" / "repos.txt")
    raw_output = cfg["raw_pr_output"]
    filtered_output = cfg["filtered_pr_output"]
    patch_pairs_output = cfg["patch_pairs_output"]
    scored_output = cfg.get("scored_output", "data/processed/scored.jsonl")
    scored_kept_output = cfg.get("scored_kept_output", "data/processed/scored_kept.jsonl")
    judge_backend = str(cfg.get("judge_backend", "heuristic")).strip() or "heuristic"

    collect_cmd = [
        sys.executable,
        "scripts/collect_github_prs.py",
        "--repos-file",
        repos_file,
        "--min-stars",
        str(min_stars),
        "--max-repos",
        str(max_repos),
        "--active-within-days",
        str(active_within_days),
        "--start-date",
        start_date,
        "--end-date",
        end_date,
        "--target-count",
        str(target_pr_count),
        "--max-prs-per-repo",
        str(cfg.get("max_prs_per_repo", 100)),
        "--max-changed-files",
        str(cfg.get("max_changed_files", 25)),
        "--max-total-changes",
        str(cfg.get("max_total_changes", 1000)),
        "--output",
        raw_output,
    ]
    repos_inline = str(cfg.get("repos", "")).strip()
    if repos_inline:
        collect_cmd.extend(["--repos", repos_inline])
    if bool(cfg.get("discover_python_repos", True)):
        collect_cmd.append("--discover-python-repos")
    run(collect_cmd, cwd=base)

    run(
        [
            sys.executable,
            "scripts/stage1_filter.py",
            "--input",
            raw_output,
            "--output",
            filtered_output,
        ],
        cwd=base,
    )

    build_patch_cmd = [
        sys.executable,
        "scripts/build_patch_pairs.py",
        "--input",
        filtered_output,
        "--output",
        patch_pairs_output,
        "--require-both",
    ]
    model_path = str(cfg.get("local_model_path", "")).strip()
    if model_path:
        build_patch_cmd.extend(["--model-path", model_path])
    run(
        build_patch_cmd,
        cwd=base,
    )

    score_cmd = [
        sys.executable,
        "scripts/score_patch_pairs.py",
        "--input",
        patch_pairs_output,
        "--output",
        scored_output,
        "--filtered-output",
        scored_kept_output,
        "--judge-backend",
        judge_backend,
        "--min-overall",
        str(cfg.get("min_overall", 3.2)),
        "--min-issue-relevance",
        str(cfg.get("min_issue_relevance", 2.8)),
        "--min-code-existence",
        str(cfg.get("min_code_existence", 3.0)),
    ]
    score_model = str(cfg.get("judge_model", "")).strip()
    score_base_url = str(cfg.get("openai_base_url", "")).strip()
    if score_model:
        score_cmd.extend(["--model", score_model])
    if score_base_url:
        score_cmd.extend(["--base-url", score_base_url])
    if bool(cfg.get("llm_fallback_to_heuristic", True)):
        score_cmd.append("--llm-fallback-to-heuristic")
    run(score_cmd, cwd=base)

    print("[done] phase1 completed")


if __name__ == "__main__":
    main()
