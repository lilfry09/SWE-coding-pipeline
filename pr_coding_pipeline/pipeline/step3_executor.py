#!/usr/bin/env python3
"""Generate eval bundles and optionally execute buggy/fixed states.

这个阶段把 patch pair 变成可验证任务：
1. 为每个样本生成一个 eval.py；
2. 尝试从 issue/test_patch 推断 pytest 命令；
3. 可选在 buggy/fixed checkout 上分别运行测试，产出 F2P 需要的失败/通过日志。
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

from pipeline_utils import ensure_dir, ensure_parent_dir, iter_jsonl, repo_slug, safe_text, shorten


def extract_pytest_command(line: str) -> str:
    """Extract a pytest command from one line of PR text or checklist markdown."""
    text = safe_text(line)
    if not text or "pytest" not in text:
        return ""

    for code in re.findall(r"`([^`]*pytest[^`]*)`", text):
        # Prefer fenced/backticked commands because PR bodies often include exact reproduction steps.
        cleaned = code.strip().lstrip("$").strip()
        if cleaned:
            return cleaned

    cleaned = re.sub(r"^\s*[-*]\s*(?:\[[ xX]\]\s*)?", "", text).strip()
    cleaned = cleaned.lstrip("$").strip()
    python_pytest_idx = cleaned.find("python -m pytest")
    if python_pytest_idx >= 0:
        return cleaned[python_pytest_idx:].strip()
    pytest_idx = cleaned.find("pytest")
    if pytest_idx >= 0:
        return cleaned[pytest_idx:].strip()
    return ""


def is_pytest_collectable_path(path: str) -> bool:
    """Return whether a path is likely directly collectable by pytest."""
    normalized = safe_text(path).replace("\\", "/").lower()
    if not normalized.endswith(".py"):
        return False
    basename = normalized.rsplit("/", 1)[-1]
    return basename.startswith("test_") or basename.endswith("_test.py")


def suggested_test_command(obj: Dict) -> str:
    """Infer the command used for F2P verification.

    Priority:
    1. exact pytest command in issue/PR text;
    2. changed test files from `test_patch`;
    3. repository-wide pytest fallback.
    """
    issue_text = safe_text(obj.get("issue_text") or obj.get("body"))
    for line in issue_text.splitlines():
        command = extract_pytest_command(line)
        if command:
            return command

    test_files = obj.get("test_patch") or []
    paths = []
    for item in test_files:
        name = safe_text((item or {}).get("filename"))
        if name and is_pytest_collectable_path(name):
            paths.append(name)
        if len(paths) >= 4:
            break
    if paths:
        # Limit to a few changed test files to keep verification cheap and targeted.
        return "python -m pytest " + " ".join(shlex.quote(path) for path in paths)
    return "python -m pytest"


def build_eval_script(command: str) -> str:
    """Render a self-contained Python runner for the inferred test command."""
    argv = shlex.split(command)
    argv_json = json.dumps(argv, ensure_ascii=False)
    return f"""#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys

COMMAND = {argv_json}

cwd = Path.cwd()
sitecustomize = cwd / "sitecustomize.py"
if not sitecustomize.exists():
    sitecustomize.write_text(
        "import warnings\\n"
        "if not hasattr(warnings, 'deprecated'):\\n"
        "    from typing_extensions import deprecated\\n"
        "    warnings.deprecated = deprecated\\n",
        encoding="utf-8",
    )
pythonpath_parts = [str(cwd)]
for name in ("src", "lib", "localstack-core"):
    candidate = cwd / name
    if candidate.exists():
        pythonpath_parts.append(str(candidate))
env = os.environ.copy()
existing_pythonpath = env.get("PYTHONPATH", "")
if existing_pythonpath:
    pythonpath_parts.append(existing_pythonpath)
env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

proc = subprocess.run(COMMAND, capture_output=True, text=True, env=env)
payload = {{
    "command": COMMAND,
    "pythonpath": env["PYTHONPATH"],
    "exit_code": proc.returncode,
    "stdout": proc.stdout,
    "stderr": proc.stderr,
}}
print(json.dumps(payload, ensure_ascii=False))
sys.exit(proc.returncode)
"""


def run_eval(eval_path: Path, cwd: Path, timeout_sec: int) -> Dict:
    """Run eval.py in a checkout directory and return truncated structured logs."""
    proc = subprocess.run(
        [sys.executable, str(eval_path)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    payload = {
        "exit_code": proc.returncode,
        "stdout": shorten(proc.stdout, 12000),
        "stderr": shorten(proc.stderr, 12000),
    }
    parsed = None
    if proc.stdout.strip():
        try:
            # eval.py prints a JSON payload on the last line; keep it when parseable.
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
        except json.JSONDecodeError:
            parsed = None
    if isinstance(parsed, dict):
        payload["eval_payload"] = parsed
    return payload


def workspace_paths(root: str, task_id: str, repo: str, buggy_subdir: str, fixed_subdir: str) -> tuple[Path, Path]:
    """Resolve buggy/fixed checkout paths for both old and repo-slug workspace layouts."""
    base = Path(root)
    by_id = base / task_id
    if by_id.exists():
        return by_id / buggy_subdir, by_id / fixed_subdir
    slug = repo_slug(repo)
    by_repo = base / slug / task_id
    return by_repo / buggy_subdir, by_repo / fixed_subdir


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate eval bundles and optionally execute buggy/fixed states")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--workspace-root", type=str, default="")
    ap.add_argument("--buggy-subdir", type=str, default="buggy")
    ap.add_argument("--fixed-subdir", type=str, default="fixed")
    ap.add_argument("--timeout-sec", type=int, default=300)
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()

    ensure_parent_dir(args.output)
    ensure_dir(args.bundle_dir)

    total = 0
    executed = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for obj in iter_jsonl(args.input):
            if args.max_tasks and total >= args.max_tasks:
                break
            total += 1

            task_id = safe_text(obj.get("id")) or f"{safe_text(obj.get('repo'))}#{obj.get('pr_number')}"
            repo = safe_text(obj.get("repo"))
            repo_dir = Path(args.bundle_dir) / repo_slug(repo) / task_id
            ensure_dir(str(repo_dir))

            command = suggested_test_command(obj)
            eval_py = (repo_dir / "eval.py").resolve()
            # Store both the executable runner and the original task row so failures are reproducible.
            eval_py.write_text(build_eval_script(command), encoding="utf-8")
            (repo_dir / "task.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

            row = {
                # This row is intentionally denormalized: downstream context builder can use it
                # without reopening the original patch-pair JSONL.
                "id": task_id,
                "repo": repo,
                "pr_number": obj.get("pr_number"),
                "title": obj.get("title"),
                "instruction": obj.get("instruction"),
                "issue_text": obj.get("issue_text") or obj.get("body"),
                "test_patch": obj.get("test_patch") or [],
                "fix_patch": obj.get("fix_patch") or [],
                "score": obj.get("score"),
                "quality_dimensions": obj.get("quality_dimensions"),
                "run_command": command,
                "bundle_dir": str(repo_dir),
                "eval_script_path": str(eval_py),
                "base_sha": ((obj.get("meta") or {}).get("base_sha") or obj.get("base_sha") or ""),
                "head_sha": ((obj.get("meta") or {}).get("head_sha") or obj.get("head_sha") or ""),
                "merge_commit_sha": ((obj.get("meta") or {}).get("merge_commit_sha") or obj.get("merge_commit_sha") or ""),
                "execution_status": "generated_only",
            }

            if args.execute:
                if not args.workspace_root:
                    raise ValueError("--workspace-root is required when --execute is set")
                buggy_dir, fixed_dir = workspace_paths(
                    args.workspace_root,
                    task_id=task_id,
                    repo=repo,
                    buggy_subdir=args.buggy_subdir,
                    fixed_subdir=args.fixed_subdir,
                )
                row["buggy_dir"] = str(buggy_dir)
                row["fixed_dir"] = str(fixed_dir)
                if buggy_dir.exists() and fixed_dir.exists():
                    # F2P signal is computed by comparing buggy and fixed outcomes downstream.
                    # Here we only capture both executions and their stdout/stderr payloads.
                    row["buggy"] = run_eval(eval_py, buggy_dir, args.timeout_sec)
                    row["fixed"] = run_eval(eval_py, fixed_dir, args.timeout_sec)
                    row["execution_status"] = "executed"
                    executed += 1
                else:
                    row["execution_status"] = "missing_checkout"

            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[done] total={total} executed={executed} output={args.output}")


if __name__ == "__main__":
    main()
