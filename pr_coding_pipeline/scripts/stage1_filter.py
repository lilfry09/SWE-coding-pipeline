#!/usr/bin/env python3
"""Stage1 filtering: SHA256 dedup + syntax check + remove doc-only samples.

Reference idea: low-cost filtering first, keep expensive validation for later stages.
"""

from __future__ import annotations

import argparse
import ast
import base64
import http.client
import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

CODE_EXTS = {
    ".py",
    ".pyi",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".go",
    ".rs",
    ".cpp",
    ".cc",
    ".c",
    ".h",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".scala",
    ".kt",
    ".swift",
}

DOC_EXTS = {".md", ".rst", ".txt", ".adoc"}
GITHUB_API = "https://api.github.com"


@dataclass
class SyntaxStats:
    strict_fail: int = 0
    skipped_no_context: int = 0
    skipped_apply_failed: int = 0


def iter_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def file_ext(name: str) -> str:
    idx = name.rfind(".")
    return name[idx:].lower() if idx >= 0 else ""


def is_code_file(name: str) -> bool:
    return file_ext(name) in CODE_EXTS


def is_doc_file(name: str) -> bool:
    ext = file_ext(name)
    if ext in DOC_EXTS:
        return True
    lower = name.lower()
    return "/docs/" in lower or lower.startswith("docs/")


def normalized_patch_text(files: List[Dict]) -> str:
    chunks: List[str] = []
    for f in files:
        filename = (f.get("filename") or "").strip()
        patch = (f.get("patch") or "").strip()
        if not filename or not patch:
            continue
        chunks.append(f"{filename}\n{patch}")
    return "\n\n".join(chunks)


def patch_sha256(files: List[Dict]) -> str:
    text = normalized_patch_text(files)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_hunk_header(line: str) -> Optional[Tuple[int, int, int, int]]:
    m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
    if not m:
        return None
    old_start = int(m.group(1))
    old_len = int(m.group(2) or "1")
    new_start = int(m.group(3))
    new_len = int(m.group(4) or "1")
    return old_start, old_len, new_start, new_len


def apply_unified_patch(base_text: str, patch: str) -> Optional[str]:
    old_lines = base_text.splitlines(keepends=True)
    out_lines: List[str] = []
    src_idx = 0
    patch_lines = patch.splitlines()
    i = 0

    while i < len(patch_lines):
        line = patch_lines[i]
        if line.startswith("@@ "):
            parsed = parse_hunk_header(line)
            if parsed is None:
                return None
            old_start, _old_len, _new_start, _new_len = parsed
            target_idx = max(old_start - 1, 0)
            if target_idx < src_idx or target_idx > len(old_lines):
                return None
            out_lines.extend(old_lines[src_idx:target_idx])
            src_idx = target_idx
            i += 1
            while i < len(patch_lines):
                hline = patch_lines[i]
                if hline.startswith("@@ "):
                    break
                if hline == r"\ No newline at end of file":
                    i += 1
                    continue
                if not hline:
                    prefix = " "
                    content = ""
                else:
                    prefix = hline[0]
                    content = hline[1:]
                content_line = content + "\n"
                if prefix == " ":
                    if src_idx >= len(old_lines) or old_lines[src_idx].rstrip("\n") != content:
                        return None
                    out_lines.append(old_lines[src_idx])
                    src_idx += 1
                elif prefix == "-":
                    if src_idx >= len(old_lines) or old_lines[src_idx].rstrip("\n") != content:
                        return None
                    src_idx += 1
                elif prefix == "+":
                    out_lines.append(content_line)
                else:
                    return None
                i += 1
            continue
        i += 1

    out_lines.extend(old_lines[src_idx:])
    return "".join(out_lines)


def github_headers(token: str) -> Dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "pr-coding-pipeline/1.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_github_file(repo: str, ref: str, path: str, token: str) -> Optional[str]:
    url = f"{GITHUB_API}/repos/{repo}/contents/{path}?ref={ref}"
    req = urllib.request.Request(url, headers=github_headers(token))
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        TimeoutError,
        http.client.RemoteDisconnected,
        json.JSONDecodeError,
    ):
        return None
    if not isinstance(payload, dict):
        return None
    content = payload.get("content") or ""
    encoding = payload.get("encoding") or ""
    if encoding == "base64" and content:
        try:
            return base64.b64decode(content).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return None
    download_url = payload.get("download_url") or ""
    if download_url:
        raw_req = urllib.request.Request(download_url, headers=github_headers(token))
        try:
            with urllib.request.urlopen(raw_req, timeout=30) as resp:
                return resp.read().decode("utf-8")
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            http.client.RemoteDisconnected,
            UnicodeDecodeError,
        ):
            return None
    return None


def base_file_text(obj: Dict, file_obj: Dict, cache: Dict[Tuple[str, str, str], Optional[str]], token: str) -> Optional[str]:
    status = (file_obj.get("status") or "").strip()
    if status == "added":
        return ""
    repo = (obj.get("repo") or "").strip()
    ref = (obj.get("base_sha") or "").strip()
    path = (file_obj.get("filename") or "").strip()
    if not repo or not ref or not path:
        return None
    key = (repo, ref, path)
    if key not in cache:
        cache[key] = fetch_github_file(repo, ref, path, token)
    return cache[key]


def python_patch_syntax_ok_with_context(
    obj: Dict,
    files: List[Dict],
    cache: Dict[Tuple[str, str, str], Optional[str]],
    stats: SyntaxStats,
    token: str,
    strict_context_syntax: bool,
) -> bool:
    if not token:
        python_files_with_patch = 0
        for f in files:
            filename = (f.get("filename") or "").strip()
            patch = (f.get("patch") or "").strip()
            if filename.endswith(".py") and patch:
                python_files_with_patch += 1
        stats.skipped_no_context += python_files_with_patch
        return not strict_context_syntax

    for f in files:
        filename = (f.get("filename") or "").strip()
        patch = (f.get("patch") or "").strip()
        if not filename.endswith(".py") or not patch:
            continue

        base_text = base_file_text(obj, f, cache, token)
        if base_text is None:
            stats.skipped_no_context += 1
            if strict_context_syntax:
                return False
            continue

        patched_text = apply_unified_patch(base_text, patch)
        if patched_text is None:
            stats.skipped_apply_failed += 1
            if strict_context_syntax:
                return False
            continue

        try:
            ast.parse(patched_text)
        except SyntaxError:
            stats.strict_fail += 1
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage1 heuristic filter")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--require-code-file", action="store_true", default=True)
    ap.add_argument("--strict-context-syntax", action="store_true")
    ap.add_argument("--github-token-env", type=str, default="GITHUB_TOKEN")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    seen_hash = set()
    kept = 0
    skip_dup = 0
    skip_doc_only = 0
    skip_no_code = 0
    skip_syntax = 0
    syntax_stats = SyntaxStats()
    cache: Dict[Tuple[str, str, str], Optional[str]] = {}
    github_token = os.environ.get(args.github_token_env, "")

    with open(args.output, "w", encoding="utf-8") as out:
        for obj in iter_jsonl(args.input):
            files = obj.get("files") or []
            if not isinstance(files, list) or not files:
                continue

            names = [(f.get("filename") or "").strip() for f in files]
            names = [n for n in names if n]
            if not names:
                continue

            if all(is_doc_file(n) for n in names):
                skip_doc_only += 1
                continue

            if args.require_code_file and not any(is_code_file(n) for n in names):
                skip_no_code += 1
                continue

            h = patch_sha256(files)
            if h in seen_hash:
                skip_dup += 1
                continue
            seen_hash.add(h)

            if not python_patch_syntax_ok_with_context(
                obj,
                files,
                cache,
                syntax_stats,
                github_token,
                args.strict_context_syntax,
            ):
                skip_syntax += 1
                continue

            obj["patch_sha256"] = h
            out.write(json.dumps(obj, ensure_ascii=False) + "\n")
            kept += 1

    print(
        "[done] "
        f"kept={kept} dup={skip_dup} doc_only={skip_doc_only} "
        f"no_code={skip_no_code} syntax={skip_syntax} "
        f"syntax_fail_strict={syntax_stats.strict_fail} "
        f"syntax_skipped_no_context={syntax_stats.skipped_no_context} "
        f"syntax_skipped_apply_failed={syntax_stats.skipped_apply_failed}"
    )


if __name__ == "__main__":
    main()
