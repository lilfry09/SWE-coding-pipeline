#!/usr/bin/env python3
"""Day 5 scaffold: prepare reusable repo environment bundles."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from pipeline_utils import ensure_dir, iter_jsonl, repo_slug, safe_text


DOCKERFILE_TEMPLATE = """FROM {base_image}

RUN apt-get update && apt-get install -y --no-install-recommends \\
    git \\
    curl \\
    ca-certificates \\
    build-essential \\
    python3-pip \\
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY bootstrap.sh /opt/bootstrap.sh
RUN chmod +x /opt/bootstrap.sh
"""


BOOTSTRAP_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail

if [ ! -d /workspace/repo/.git ]; then
  echo "[info] clone your target repo into /workspace/repo before evaluation"
fi

python3 -m pip install -U pip setuptools wheel
if [ -f /workspace/repo/requirements.txt ]; then
  python3 -m pip install -r /workspace/repo/requirements.txt || true
fi

echo "[done] base environment bootstrap completed"
"""


def collect_repo_samples(path: str) -> Dict[str, List[Dict]]:
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for obj in iter_jsonl(path):
        repo = safe_text(obj.get("repo"))
        if repo:
            groups[repo].append(obj)
    return groups


def top_sample_ids(rows: List[Dict], limit: int) -> List[str]:
    ids = []
    for row in rows[:limit]:
        sample_id = safe_text(row.get("id"))
        if sample_id:
            ids.append(sample_id)
    return ids


def default_test_command(rows: List[Dict]) -> str:
    for row in rows:
        body = safe_text(row.get("issue_text") or row.get("body"))
        for line in body.splitlines():
            ln = line.strip()
            if "pytest" in ln:
                return ln.lstrip("$").strip()
    return "python -m pytest"


def build_docker_image(repo_dir: Path, image_name: str, build: bool = True) -> bool:
    """Build Docker image from Dockerfile in repo_dir."""
    if not build:
        print(f"[skip] building image for {image_name}")
        return True
    
    dockerfile_path = repo_dir / "Dockerfile"
    if not dockerfile_path.exists():
        print(f"[warn] Dockerfile not found at {dockerfile_path}")
        return False
    
    try:
        cmd = ["docker", "build", "-t", image_name, "-f", str(dockerfile_path), str(repo_dir)]
        print(f"[info] building image: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=1800)
        
        if result.returncode != 0:
            print(f"[warn] docker build failed for {image_name}: {result.stderr[:500]}")
            return False
        
        print(f"[ok] built image: {image_name}")
        return True
    except subprocess.TimeoutExpired:
        print(f"[warn] docker build timeout for {image_name}")
        return False
    except Exception as e:
        print(f"[warn] docker build error for {image_name}: {e}")
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare reusable repo environment bundles for Day 5")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-repos", type=int, default=15)
    ap.add_argument("--min-tasks-per-repo", type=int, default=1)
    ap.add_argument("--base-image", type=str, default="python:3.11-slim")
    ap.add_argument("--build", action="store_true", help="Actually build Docker images")
    ap.add_argument("--image-prefix", type=str, default="pr-coding-env", help="Prefix for image names")
    args = ap.parse_args()

    ensure_dir(args.output_dir)
    groups = collect_repo_samples(args.input)
    ranked = sorted(groups.items(), key=lambda x: len(x[1]), reverse=True)

    summary_path = Path(args.output_dir) / "repo_envs.jsonl"
    kept = 0
    built = 0
    with open(summary_path, "w", encoding="utf-8") as summary:
        for repo, rows in ranked[: args.max_repos]:
            if len(rows) < args.min_tasks_per_repo:
                continue
            slug = repo_slug(repo)
            repo_dir = Path(args.output_dir) / slug
            ensure_dir(str(repo_dir))

            dockerfile = DOCKERFILE_TEMPLATE.format(base_image=args.base_image)
            (repo_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")
            (repo_dir / "bootstrap.sh").write_text(BOOTSTRAP_TEMPLATE, encoding="utf-8")

            image_name = f"{args.image_prefix}-{slug}"
            build_success = build_docker_image(repo_dir, image_name, args.build)
            if build_success:
                built += 1

            manifest = {
                "repo": repo,
                "repo_slug": slug,
                "task_count": len(rows),
                "sample_ids": top_sample_ids(rows, 20),
                "base_image": args.base_image,
                "default_test_command": default_test_command(rows),
                "dockerfile_path": str(repo_dir / "Dockerfile"),
                "bootstrap_path": str(repo_dir / "bootstrap.sh"),
                "image_name": image_name,
                "image_built": build_success,
            }
            (repo_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            summary.write(json.dumps(manifest, ensure_ascii=False) + "\n")
            kept += 1

    print(f"[done] repos={kept} images_built={built} summary={summary_path}")


if __name__ == "__main__":
    main()
