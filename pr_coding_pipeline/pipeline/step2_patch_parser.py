#!/usr/bin/env python3
"""Build patch_pairs.jsonl with test_patch/fix_patch split and instruction synthesis.

输入是 step1_fetcher 抓到的 raw PR rows；输出是更适合训练/验证的 patch pair：
`test_patch` 表示新增或修改的测试，`fix_patch` 表示模型应该学习生成的实现补丁。
这个拆分是 repo-level coding agent 数据构造的第一层结构化。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import PurePosixPath
from typing import Dict, Iterable, List, Tuple

TEST_DIR_NAMES = {
    "__tests__",
    "test",
    "tests",
}

SPEC_SUFFIXES = (
    ".spec.py",
    ".spec.js",
    ".spec.jsx",
    ".spec.ts",
    ".spec.tsx",
)


def iter_jsonl(path: str) -> Iterable[Dict]:
    """Stream JSONL rows without loading the full PR dump into memory."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def is_test_file(name: str) -> bool:
    """Heuristically decide whether a changed file is a test/spec file."""
    normalized = name.replace("\\", "/").strip().lower()
    if not normalized:
        return False

    path = PurePosixPath(normalized)
    parts = set(path.parts[:-1])
    basename = path.name

    if basename == "conftest.py":
        # conftest.py can be project config in root or pytest fixtures under tests/.
        # We keep root conftest too because it often changes test behavior.
        return bool(parts & TEST_DIR_NAMES) or len(path.parts) == 1
    if basename.startswith("test_") or basename.endswith("_test.py"):
        return True
    if basename.endswith(SPEC_SUFFIXES):
        return True
    return bool(parts & TEST_DIR_NAMES)


def split_test_fix(files: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """Split raw GitHub changed files into test patches and implementation patches."""
    test_files: List[Dict] = []
    fix_files: List[Dict] = []
    for f in files:
        filename = (f.get("filename") or "").strip()
        patch = (f.get("patch") or "").strip()
        if not filename or not patch:
            continue
        row = {
            # Keep only fields needed downstream. This avoids carrying large API metadata
            # through later stages where JSONL rows already become long-context samples.
            "filename": filename,
            "patch": patch,
            "status": (f.get("status") or "").strip(),
        }
        if is_test_file(filename):
            test_files.append(row)
        else:
            fix_files.append(row)
    return test_files, fix_files


def synthesize_instruction(obj: Dict, test_files: List[Dict], fix_files: List[Dict]) -> str:
    """Create a compact natural-language repair instruction from PR metadata."""
    title = (obj.get("title") or "").strip()
    body = (obj.get("body") or "").strip()
    repo = obj.get("repo")
    pr_number = obj.get("pr_number")

    hints = []
    if test_files:
        # Tests are the strongest executable specification in a PR sample.
        hints.append("优先满足新增/修改测试的行为预期")
    if len(fix_files) >= 3:
        # Multi-file patches should signal cross-file reasoning rather than single-function edits.
        hints.append("修复方案需要覆盖多文件协同改动")
    if body:
        hints.append("参考 PR 描述中的约束与边界条件")

    hint_line = "；".join(hints) if hints else "保持最小必要改动并确保回归测试通过"

    return (
        "请根据下面问题描述生成代码补丁。"
        f"目标仓库: {repo}，PR: {pr_number}。"
        f"标题: {title}。"
        f"补充要求: {hint_line}。"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build patch pairs dataset")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--require-both", action="store_true", help="require both test and fix patches")
    ap.add_argument("--max-files", type=int, default=12)
    ap.add_argument("--model-path", type=str, default=os.environ.get("LOCAL_QWEN_MODEL", ""))
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    kept = 0
    skipped = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for obj in iter_jsonl(args.input):
            files = obj.get("files") or []
            if not isinstance(files, list) or not files:
                # Without file-level patches we cannot build either target patch or evidence.
                skipped += 1
                continue

            title = (obj.get("title") or "").strip()
            test_patch, fix_patch = split_test_fix(files[: args.max_files])
            if args.require_both and (not test_patch or not fix_patch):
                # Strict mode keeps only samples with both executable spec and implementation target.
                skipped += 1
                continue
            if not fix_patch:
                # A PR with only tests is not useful for patch-generation SFT.
                skipped += 1
                continue

            row = {
                # Stable id is used later for workspace paths, split assignment, and dedupe.
                "id": obj.get("uid") or f"{obj.get('repo')}#{obj.get('pr_number')}",
                "repo": obj.get("repo"),
                "pr_number": obj.get("pr_number"),
                "title": title,
                "instruction": synthesize_instruction(obj, test_patch, fix_patch),
                "issue_text": (obj.get("body") or "").strip(),
                "test_patch": test_patch,
                "fix_patch": fix_patch,
                # Critical fields for Phase 2 checkout: step3 needs these to reconstruct
                # buggy/fixed workspaces and run F2P verification.
                "base_sha": obj.get("base_sha") or "",
                "head_sha": obj.get("head_sha") or "",
                "merge_commit_sha": obj.get("merge_commit_sha") or "",
                "base_ref": obj.get("base_ref"),
                "head_ref": obj.get("head_ref"),
                "meta": {
                    "score": obj.get("score"),
                    "html_url": obj.get("html_url"),
                    "local_model_path": args.model_path,
                    "changed_files": obj.get("changed_files"),
                    "additions": obj.get("additions"),
                    "deletions": obj.get("deletions"),
                    "base_ref": obj.get("base_ref"),
                    "head_ref": obj.get("head_ref"),
                    "base_sha": obj.get("base_sha"),
                    "head_sha": obj.get("head_sha"),
                    "merge_commit_sha": obj.get("merge_commit_sha"),
                    "comments_count": obj.get("comments_count"),
                    "review_comments_count": obj.get("review_comments_count"),
                    "commits_count": obj.get("commits_count"),
                },
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1

    print(f"[done] kept={kept} skipped={skipped} output={args.output}")


if __name__ == "__main__":
    main()
