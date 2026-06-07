#!/usr/bin/env python3
"""Day 6 core: checkout repos to buggy/fixed states for dual execution."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Dict, Optional

from pipeline_utils import ensure_dir, iter_jsonl, repo_slug, safe_text


def git_command_prefix() -> list[str]:
    """Return a git command prefix, bypassing broken global proxy by default.

    Set PR_PIPELINE_USE_GIT_PROXY=1 to respect the user's global Git proxy.
    """
    use_proxy = os.environ.get("PR_PIPELINE_USE_GIT_PROXY", "").strip().lower()
    if use_proxy in {"1", "true", "yes", "on"}:
        return ["git", "-c", "core.longpaths=true"]
    return ["git", "-c", "core.longpaths=true", "-c", "http.proxy=", "-c", "https.proxy="]


def run_git(cmd: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    """Run git command with error handling."""
    return subprocess.run(
        git_command_prefix() + cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=check,
    )


def force_remove_tree(path: Path) -> None:
    """Remove a directory tree, clearing read-only bits on Windows if needed."""
    if not path.exists():
        return

    def onerror(func, failed_path, _exc_info):
        try:
            os.chmod(failed_path, stat.S_IWRITE)
            func(failed_path)
        except Exception:
            raise

    shutil.rmtree(path, onerror=onerror)


def clone_repo(repo_url: str, target_dir: Path, depth: int = 1) -> bool:
    """Clone repository with a fast path and a more robust fallback."""
    if target_dir.exists():
        return True

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    clone_attempts = [
        git_command_prefix()
        + ["clone", "--filter=blob:none", "--depth", str(depth), repo_url, str(target_dir)],
        git_command_prefix() + ["clone", "--filter=blob:none", repo_url, str(target_dir)],
        git_command_prefix() + ["clone", repo_url, str(target_dir)],
    ]
    for idx, cmd in enumerate(clone_attempts, start=1):
        try:
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=900 if idx > 1 else 300,
            )
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            print(f"[warn] clone attempt {idx} failed for {repo_url}: {e}")
            if target_dir.exists():
                force_remove_tree(target_dir)
    return False


def fetch_commit(repo_dir: Path, commit_sha: str) -> bool:
    """Fetch specific commit if not available locally."""
    if not commit_sha:
        return False
    try:
        # Check if commit exists
        result = run_git(["cat-file", "-e", commit_sha], repo_dir, check=False)
        if result.returncode == 0:
            return True

        fetch_attempts = [
            ["fetch", "origin", commit_sha, "--depth=1"],
            ["fetch", "--filter=blob:none", "--depth=200", "origin"],
            ["fetch", "--filter=blob:none", "origin"],
        ]
        for cmd in fetch_attempts:
            run_git(cmd, repo_dir, check=False)
            result = run_git(["cat-file", "-e", commit_sha], repo_dir, check=False)
            if result.returncode == 0:
                return True
        return False
    except Exception as e:
        print(f"[warn] failed to fetch {commit_sha}: {e}")
        return False


def checkout_to_commit(source_dir: Path, target_dir: Path, commit_sha: str) -> bool:
    """Checkout repo to specific commit in target directory."""
    try:
        # Remove target if exists
        if target_dir.exists():
            force_remove_tree(target_dir)

        # Copy repo
        shutil.copytree(source_dir, target_dir, symlinks=True)

        # Checkout to commit
        run_git(["checkout", "-f", commit_sha], target_dir)

        # Clean untracked files
        run_git(["clean", "-fdx"], target_dir)

        return True
    except Exception as e:
        print(f"[warn] failed to checkout {commit_sha}: {e}")
        return False


def apply_patch(repo_dir: Path, patch_items: list[Dict]) -> bool:
    """Apply patch from patch items."""
    if not patch_items:
        return True

    try:
        patch_parts = []
        for item in patch_items:
            filename = safe_text(item.get("filename"))
            patch_content = safe_text(item.get("patch"))
            status = safe_text(item.get("status"))

            if not filename or not patch_content:
                continue

            inferred_status = infer_patch_status(patch_content, status)
            patch_parts.append(build_unified_diff(filename, patch_content, inferred_status))

        if not patch_parts:
            return True

        patch_file = repo_dir / ".temp_patch.diff"
        patch_file.write_text("\n".join(patch_parts) + "\n", encoding="utf-8")
        try:
            result = subprocess.run(
                git_command_prefix()
                + ["apply", "--whitespace=fix", "--recount", str(patch_file.resolve())],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                check=False,
            )
        finally:
            if patch_file.exists():
                patch_file.unlink()

        if result.returncode != 0:
            print(f"[warn] patch apply failed: {result.stderr[:300]}")
            return False

        return True
    except Exception as e:
        print(f"[warn] failed to apply patch: {e}")
        return False


def ensure_dynamic_version_file(repo_dir: Path) -> None:
    """Create a setuptools-scm version_file placeholder when checkout lacks it."""
    pyproject = repo_dir / "pyproject.toml"
    if not pyproject.exists():
        return
    match = re.search(r'^\s*version_file\s*=\s*["\']([^"\']+)["\']', pyproject.read_text(encoding="utf-8", errors="ignore"), re.M)
    if not match:
        return
    version_file = repo_dir / match.group(1)
    if version_file.exists():
        return
    version_file.parent.mkdir(parents=True, exist_ok=True)
    version_file.write_text('__version__ = "0.0.0"\n', encoding="utf-8")


def infer_patch_status(patch_content: str, status: str) -> str:
    normalized = status.strip().lower()
    if normalized:
        return normalized
    first_hunk = next((ln for ln in patch_content.splitlines() if ln.startswith("@@")), "")
    if re.match(r"^@@ -0(?:,0)? \+\d+(?:,\d+)? @@", first_hunk):
        return "added"
    if re.match(r"^@@ -\d+(?:,\d+)? \+0(?:,0)? @@", first_hunk):
        return "removed"
    return "modified"


def build_unified_diff(filename: str, patch_content: str, status: str) -> str:
    old_header = f"a/{filename}"
    new_header = f"b/{filename}"
    mode_lines = []
    if status in {"added", "add", "new", "new file"}:
        old_header = "/dev/null"
        mode_lines.append("new file mode 100644")
    elif status in {"removed", "delete", "deleted"}:
        new_header = "/dev/null"
        mode_lines.append("deleted file mode 100644")
    lines = [
        f"diff --git a/{filename} b/{filename}",
        *mode_lines,
        f"--- {old_header}",
        f"+++ {new_header}",
        patch_content.rstrip(),
    ]
    return "\n".join(lines)


def setup_task_workspace(
    *,
    task_id: str,
    repo: str,
    base_sha: str,
    head_sha: str,
    test_patch: list[Dict],
    fix_patch: list[Dict],
    workspace_root: Path,
    cache_dir: Path,
    buggy_subdir: str,
    fixed_subdir: str,
) -> Optional[Dict]:
    """Setup buggy and fixed workspace for a task."""

    # Determine repo URL
    if repo.startswith("http"):
        repo_url = repo
    else:
        repo_url = f"https://github.com/{repo}.git"

    slug = repo_slug(repo)
    cache_repo_dir = cache_dir / slug

    # Clone repo to cache
    if not clone_repo(repo_url, cache_repo_dir, depth=50):
        return {
            "task_id": task_id,
            "repo": repo,
            "status": "failed",
            "error": "clone_failed",
        }

    # Fetch required commits
    if not fetch_commit(cache_repo_dir, base_sha):
        print(f"[warn] {task_id}: cannot fetch base_sha {base_sha}")
        return {
            "task_id": task_id,
            "repo": repo,
            "status": "failed",
            "error": f"missing_base_commit:{base_sha}",
        }

    # Setup workspace directories
    task_workspace = workspace_root / task_id
    buggy_dir = task_workspace / buggy_subdir
    fixed_dir = task_workspace / fixed_subdir

    # Checkout buggy state: base + reference tests.
    if not checkout_to_commit(cache_repo_dir, buggy_dir, base_sha):
        return {
            "task_id": task_id,
            "repo": repo,
            "status": "failed",
            "error": f"buggy_checkout_failed:{base_sha}",
        }
    if not apply_patch(buggy_dir, test_patch):
        return {
            "task_id": task_id,
            "repo": repo,
            "status": "failed",
            "error": "apply_test_patch_failed:buggy",
        }
    ensure_dynamic_version_file(buggy_dir)

    # Checkout fixed state: base + reference tests + candidate fix.
    if not checkout_to_commit(cache_repo_dir, fixed_dir, base_sha):
        return {
            "task_id": task_id,
            "repo": repo,
            "status": "failed",
            "error": f"fixed_checkout_failed:{base_sha}",
        }
    if not apply_patch(fixed_dir, test_patch):
        return {
            "task_id": task_id,
            "repo": repo,
            "status": "failed",
            "error": "apply_test_patch_failed:fixed",
        }
    if not apply_patch(fixed_dir, fix_patch):
        return {
            "task_id": task_id,
            "repo": repo,
            "status": "failed",
            "error": "apply_fix_patch_failed",
        }
    ensure_dynamic_version_file(fixed_dir)

    return {
        "task_id": task_id,
        "repo": repo,
        "buggy_dir": str(buggy_dir),
        "fixed_dir": str(fixed_dir),
        "base_sha": base_sha,
        "head_sha": head_sha,
        "status": "success",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Checkout repos to buggy/fixed states")
    ap.add_argument("--input", required=True, help="Input JSONL with scored patch pairs")
    ap.add_argument("--output", required=True, help="Output JSONL with checkout status")
    ap.add_argument("--workspace-root", required=True, help="Root directory for task workspaces")
    ap.add_argument("--cache-dir", required=True, help="Directory for cached repo clones")
    ap.add_argument("--buggy-subdir", type=str, default="buggy")
    ap.add_argument("--fixed-subdir", type=str, default="fixed")
    ap.add_argument("--max-tasks", type=int, default=0)
    args = ap.parse_args()

    workspace_root = Path(args.workspace_root)
    cache_dir = Path(args.cache_dir)
    ensure_dir(str(workspace_root))
    ensure_dir(str(cache_dir))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    total = 0
    success = 0

    with open(args.output, "w", encoding="utf-8") as out:
        for obj in iter_jsonl(args.input):
            if args.max_tasks and total >= args.max_tasks:
                break

            total += 1
            task_id = safe_text(obj.get("id")) or f"{safe_text(obj.get('repo'))}#{obj.get('pr_number')}"
            repo = safe_text(obj.get("repo"))

            # Extract commit SHAs
            meta = obj.get("meta") or {}
            base_sha = safe_text(meta.get("base_sha") or obj.get("base_sha") or "")
            head_sha = safe_text(meta.get("head_sha") or obj.get("head_sha") or "")

            if not base_sha:
                print(f"[skip] {task_id}: missing base_sha")
                result = dict(obj)
                result["checkout_status"] = "missing_base_sha"
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                continue

            fix_patch = obj.get("fix_patch") or []
            test_patch = obj.get("test_patch") or []

            result = setup_task_workspace(
                task_id=task_id,
                repo=repo,
                base_sha=base_sha,
                head_sha=head_sha,
                test_patch=test_patch,
                fix_patch=fix_patch,
                workspace_root=workspace_root,
                cache_dir=cache_dir,
                buggy_subdir=args.buggy_subdir,
                fixed_subdir=args.fixed_subdir,
            )

            if result and result.get("status") == "success":
                success += 1
                output_obj = dict(obj)
                output_obj.update(result)
                output_obj["checkout_status"] = "success"
                out.write(json.dumps(output_obj, ensure_ascii=False) + "\n")
                print(f"[ok] {task_id} ({success}/{total})")
            else:
                output_obj = dict(obj)
                output_obj["checkout_status"] = "failed"
                if result and result.get("error"):
                    output_obj["checkout_error"] = result["error"]
                out.write(json.dumps(output_obj, ensure_ascii=False) + "\n")
                print(f"[fail] {task_id}")

    print(f"\n[done] total={total} success={success} output={args.output}")


if __name__ == "__main__":
    main()
