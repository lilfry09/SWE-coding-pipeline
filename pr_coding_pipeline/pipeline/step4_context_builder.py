#!/usr/bin/env python3
"""Build repo-level context and verified trajectory evidence for F2P samples.

这个阶段把 step3 的执行结果扩展成长上下文 Agent 数据：
repo tree、reference patch 涉及的 relevant files、相似但不一定相关的 distractor files、
failing log，以及从 issue -> log -> file -> patch 的 evidence chain。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from pipeline_utils import ensure_parent_dir, iter_jsonl, safe_text, shorten
from pipeline.schema import TIER_BRONZE, TIER_GOLD, TIER_SILVER


EXCLUDED_DIRS = {
    # Skip large/generated/cache directories so repo tree and context files stay within token budget.
    ".git",
    ".hg",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "site-packages",
    "venv",
}

TEXT_EXTS = {
    # File types we are willing to place into model context. Binary or vendored files are ignored.
    ".cfg",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".pyi",
    ".rst",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
}


def normalize_repo_path(path: str) -> str:
    """Normalize a repository-relative path and drop unsafe traversal components."""
    normalized = safe_text(path).replace("\\", "/").lstrip("/")
    parts = []
    for part in normalized.split("/"):
        if not part or part == ".":
            continue
        if part == "..":
            # Do not allow patch metadata to escape the checkout root.
            continue
        parts.append(part)
    return "/".join(parts)


def patch_paths(rows: Sequence[Dict]) -> List[str]:
    """Extract unique normalized filenames from patch rows."""
    out = []
    seen = set()
    for item in rows:
        path = normalize_repo_path((item or {}).get("filename"))
        if not path or path in seen:
            continue
        out.append(path)
        seen.add(path)
    return out


def is_excluded(path: Path) -> bool:
    """Return whether a relative path is under a directory excluded from prompt context."""
    return any(part in EXCLUDED_DIRS for part in path.parts)


def is_probably_text(path: Path) -> bool:
    """Cheap text-file heuristic based on extension and common uppercase config files."""
    if path.suffix.lower() in TEXT_EXTS:
        return True
    return path.suffix == "" and path.name.isupper()


def safe_relative(root: Path, rel_path: str) -> Path | None:
    """Resolve rel_path under root, returning None if it would escape the workspace."""
    normalized = normalize_repo_path(rel_path)
    if not normalized:
        return None
    candidate = (root / normalized).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def read_text_file(root: Path, rel_path: str, max_chars: int) -> Dict | None:
    """Read one repository file into a ContextFile row, with safety and truncation."""
    candidate = safe_relative(root, rel_path)
    if candidate is None or not candidate.exists() or not candidate.is_file():
        return None
    if is_excluded(candidate.relative_to(root)):
        return None
    if not is_probably_text(candidate):
        return None
    try:
        text = candidate.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return {
        "path": normalize_repo_path(rel_path),
        "content": shorten(text, max_chars),
        # Record truncation so downstream analysis can tell whether context budget hid content.
        "truncated": len(text.strip()) > max_chars,
    }


def iter_repo_files(root: Path) -> Iterable[Path]:
    """Yield repository files in deterministic order while pruning excluded directories."""
    if not root.exists():
        return
    for current_root, dirs, files in os.walk(root):
        current = Path(current_root)
        rel_current = current.relative_to(root)
        # Mutating dirs in-place tells os.walk not to descend into excluded/generated dirs.
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS)
        if is_excluded(rel_current):
            dirs[:] = []
            continue
        for name in sorted(files):
            rel = (current / name).relative_to(root)
            if not is_excluded(rel):
                yield rel


def build_repo_tree(root: Path, *, max_entries: int, max_chars: int) -> str:
    """Build a bounded textual repo tree for file-localization context."""
    lines = []
    for rel in iter_repo_files(root):
        lines.append(rel.as_posix())
        if len(lines) >= max_entries:
            lines.append("...[truncated]")
            break
    return shorten("\n".join(lines), max_chars)


def relevant_files(row: Dict, root: Path, *, max_file_chars: int) -> List[Dict]:
    """Read files modified by the reference fix patch from the buggy workspace."""
    files = []
    for path in patch_paths(row.get("fix_patch") or []):
        item = read_text_file(root, path, max_file_chars)
        if item is None:
            # Keep a path-only placeholder so the evidence chain still records the target file.
            item = {"path": path, "content": "", "truncated": False}
        item["source"] = "fix_patch"
        item["reason"] = "modified_by_reference_patch"
        files.append(item)
    return files


def distractor_candidates(row: Dict, root: Path, relevant_paths: Sequence[str]) -> List[tuple[str, str]]:
    """Find plausible but non-reference files to make localization less trivial."""
    relevant_set = set(relevant_paths)
    candidate_pairs: List[tuple[str, str]] = []
    target_dirs = {Path(path).parent.as_posix() for path in relevant_paths if path}
    target_exts = {Path(path).suffix.lower() for path in relevant_paths if Path(path).suffix}
    # Issue/title keywords give lightweight semantic neighbors without calling an embedding model.
    issue_words = {
        token
        for token in safe_text(row.get("issue_text") or row.get("title")).lower().replace("_", " ").split()
        if len(token) >= 4
    }

    for rel in iter_repo_files(root):
        rel_posix = rel.as_posix()
        if rel_posix in relevant_set:
            continue
        if not is_probably_text(root / rel):
            continue
        reason = ""
        if rel.parent.as_posix() in target_dirs:
            # Same directory distractors test whether the model can identify the exact file.
            reason = "same_directory"
        elif rel.suffix.lower() in target_exts:
            # Same extension distractors preserve language/framework similarity.
            reason = "same_extension"
        elif issue_words and any(word in rel_posix.lower() for word in issue_words):
            # Keyword matches simulate retrieval noise from simple lexical search.
            reason = "keyword_match"
        if reason:
            candidate_pairs.append((rel_posix, reason))
    return candidate_pairs


def distractor_files(
    row: Dict,
    root: Path,
    relevant_paths: Sequence[str],
    *,
    max_distractors: int,
    max_file_chars: int,
) -> List[Dict]:
    """Read a bounded set of distractor files with recorded selection reasons."""
    files = []
    seen = set()
    for path, reason in distractor_candidates(row, root, relevant_paths):
        if path in seen:
            continue
        item = read_text_file(root, path, max_file_chars)
        if item is None:
            continue
        item["source"] = "distractor"
        item["reason"] = reason
        files.append(item)
        seen.add(path)
        if len(files) >= max_distractors:
            break
    return files


def failing_log(row: Dict) -> str:
    """Extract stdout/stderr from the buggy execution payload."""
    buggy = row.get("buggy") or {}
    if not isinstance(buggy, dict):
        return ""
    payload = buggy.get("eval_payload") or {}
    if not isinstance(payload, dict):
        payload = {}
    parts = [
        safe_text(payload.get("stdout") or buggy.get("stdout")),
        safe_text(payload.get("stderr") or buggy.get("stderr")),
    ]
    return "\n\n".join(part for part in parts if part).strip()


def build_evidence_chain(row: Dict) -> List[Dict]:
    """Construct a compact trace: issue -> failing log -> files/tests -> reference patch."""
    chain: List[Dict] = []
    issue = safe_text(row.get("issue_text") or row.get("body"))
    if issue:
        # Issue text is the user's original task specification.
        chain.append({"type": "issue", "content": shorten(issue, 4000)})
    log = failing_log(row)
    if log:
        # Failing log is the environment observation that should guide repair.
        chain.append(
            {
                "type": "failing_log",
                "content": shorten(log, 5000),
                "command": safe_text(row.get("run_command")),
            }
        )
    for item in row.get("relevant_files") or []:
        # Relevant files are derived from the reference fix patch, used here as supervised evidence.
        chain.append(
            {
                "type": "relevant_file",
                "path": item.get("path"),
                "reason": item.get("reason") or "modified_by_reference_patch",
            }
        )
    for item in row.get("test_patch") or []:
        # Test patch explains expected behavior and often becomes the strongest signal.
        chain.append(
            {
                "type": "test_patch",
                "path": normalize_repo_path(item.get("filename")),
                "reason": "defines_expected_behavior",
            }
        )
    for item in row.get("fix_patch") or []:
        # Fix patch remains marked as reference_solution for traceability.
        chain.append(
            {
                "type": "fix_patch",
                "path": normalize_repo_path(item.get("filename")),
                "reason": "reference_solution",
            }
        )
    return chain


def assign_data_tier(row: Dict) -> str:
    """Assign gold/silver/bronze quality tier based on verification and context completeness."""
    verification = row.get("verification") or {}
    f2p_pass = bool(verification.get("f2p_pass"))
    anti_cheat_pass = verification.get("anti_cheat_pass", True)
    has_context = bool(row.get("repo_tree") and row.get("relevant_files") and row.get("evidence_chain"))
    if f2p_pass and anti_cheat_pass and has_context:
        return TIER_GOLD
    if f2p_pass:
        return TIER_SILVER
    return TIER_BRONZE


def workspace_root_for(row: Dict) -> Path | None:
    """Return the buggy workspace root, because context should reflect pre-fix code."""
    buggy_dir = safe_text(row.get("buggy_dir"))
    if buggy_dir:
        return Path(buggy_dir)
    return None


def enrich_context(
    row: Dict,
    *,
    max_tree_entries: int = 1200,
    max_tree_chars: int = 20000,
    max_file_chars: int = 12000,
    max_distractors: int = 6,
) -> Dict:
    """Add repo tree, context files, evidence chain, and data tier to one row."""
    enriched = dict(row)
    root = workspace_root_for(enriched)
    if root is None or not root.exists():
        # Missing workspace should not drop the sample entirely; it becomes lower-tier data.
        enriched.setdefault("repo_tree", "")
        enriched.setdefault("relevant_files", [])
        enriched.setdefault("distractor_files", [])
        enriched["evidence_chain"] = build_evidence_chain(enriched)
        enriched["context_status"] = "missing_buggy_dir"
        enriched["data_tier"] = assign_data_tier(enriched)
        return enriched

    enriched["repo_tree"] = build_repo_tree(root, max_entries=max_tree_entries, max_chars=max_tree_chars)
    rel_files = relevant_files(enriched, root, max_file_chars=max_file_chars)
    enriched["relevant_files"] = rel_files
    rel_paths = [item["path"] for item in rel_files if item.get("path")]
    enriched["distractor_files"] = distractor_files(
        # Distractors are selected after relevant files so they can exclude reference paths.
        enriched,
        root,
        rel_paths,
        max_distractors=max_distractors,
        max_file_chars=max_file_chars,
    )
    enriched["evidence_chain"] = build_evidence_chain(enriched)
    enriched["context_status"] = "context_built"
    enriched["data_tier"] = assign_data_tier(enriched)
    return enriched


def main() -> None:
    ap = argparse.ArgumentParser(description="Build repo context and evidence chains for verified tasks")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-tree-entries", type=int, default=1200)
    ap.add_argument("--max-tree-chars", type=int, default=20000)
    ap.add_argument("--max-file-chars", type=int, default=12000)
    ap.add_argument("--max-distractors", type=int, default=6)
    ap.add_argument("--max-tasks", type=int, default=0)
    args = ap.parse_args()

    ensure_parent_dir(args.output)
    total = 0
    with open(args.output, "w", encoding="utf-8") as out:
        for row in iter_jsonl(args.input):
            if args.max_tasks and total >= args.max_tasks:
                break
            total += 1
            enriched = enrich_context(
                row,
                max_tree_entries=args.max_tree_entries,
                max_tree_chars=args.max_tree_chars,
                max_file_chars=args.max_file_chars,
                max_distractors=args.max_distractors,
            )
            out.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    print(f"[done] total={total} output={args.output}")


if __name__ == "__main__":
    main()
