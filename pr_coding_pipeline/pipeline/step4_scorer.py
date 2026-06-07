#!/usr/bin/env python3
"""Quality scoring for patch-pair or raw PR samples.

这个阶段给每条 PR/patch-pair 做质量过滤，目的是减少低质量训练样本：
issue 不清楚、patch 太空、代码信号太弱、或者难度太低/太高的样本都会被降分。
支持 deterministic heuristic，也支持 OpenAI-compatible LLM judge。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from typing import Dict, List, Tuple

from pipeline_utils import (
    ensure_parent_dir,
    extract_json_object,
    iter_jsonl,
    load_api_key,
    openai_compatible_chat,
    patch_hunk_count,
    patch_total_chars,
    safe_int,
    safe_text,
    shorten,
)


STOPWORDS = {
    # Small stopword list for lightweight lexical overlap scoring.
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "when",
    "what",
    "does",
    "your",
    "have",
    "been",
    "will",
    "just",
    "than",
    "then",
    "tests",
    "test",
    "code",
    "fix",
    "issue",
}


def clamp_score(x: float) -> float:
    """Clamp a dimension score into the 1.0-5.0 judge scale."""
    return round(max(1.0, min(5.0, x)), 4)


def extract_files(obj: Dict) -> List[Dict]:
    """Return file patch rows from either raw PR shape or split patch-pair shape."""
    if isinstance(obj.get("files"), list) and obj.get("files"):
        return obj["files"]
    rows: List[Dict] = []
    for key in ("test_patch", "fix_patch"):
        # Patch-pair rows already separated test and fix patches; merge them for scoring.
        for item in obj.get(key) or []:
            if not isinstance(item, dict):
                continue
            rows.append(
                {
                    "filename": item.get("filename"),
                    "patch": item.get("patch"),
                }
            )
    return rows


def extract_issue_text(obj: Dict) -> str:
    """Collect all user-facing task text that explains why the patch exists."""
    parts = [
        safe_text(obj.get("title")),
        safe_text(obj.get("instruction")),
        safe_text(obj.get("issue_text")),
        safe_text(obj.get("body")),
    ]
    return "\n\n".join([p for p in parts if p]).strip()


def extract_meta(obj: Dict) -> Dict:
    """Return metadata dict if present; older rows may not have one."""
    meta = obj.get("meta") or {}
    return meta if isinstance(meta, dict) else {}


def keyword_set(text: str) -> set[str]:
    """Tokenize a text into coarse keywords for issue/patch relevance heuristics."""
    words = re.findall(r"[A-Za-z_]{3,}", safe_text(text).lower())
    return {w for w in words if w not in STOPWORDS}


def keyword_overlap(a: str, b: str) -> float:
    """Jaccard-style lexical overlap between issue text and patch/file text."""
    sa = keyword_set(a)
    sb = keyword_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def heuristic_dimensions(obj: Dict) -> Tuple[Dict[str, float], List[str]]:
    """Score a sample with deterministic heuristics on three dimensions."""
    files = extract_files(obj)
    meta = extract_meta(obj)
    issue_text = extract_issue_text(obj)
    title = safe_text(obj.get("title"))
    filenames = " ".join([safe_text(f.get("filename")) for f in files])
    patch_text = "\n\n".join([safe_text(f.get("patch")) for f in files])
    test_patch = obj.get("test_patch") or []
    fix_patch = obj.get("fix_patch") or []

    total_chars = patch_total_chars(files)
    hunk_count = patch_hunk_count(files)
    file_count = len([f for f in files if safe_text((f or {}).get("patch"))])
    changed_files = safe_int(meta.get("changed_files") or obj.get("changed_files") or file_count, file_count)
    comments = safe_int(meta.get("comments_count") or obj.get("comments_count"))
    review_comments = safe_int(meta.get("review_comments_count") or obj.get("review_comments_count"))
    commits = safe_int(meta.get("commits_count") or obj.get("commits_count"), 1)
    issue_link = bool(re.search(r"(fix|fixes|close|closes|resolve|resolves)\s+#\d+", issue_text.lower()))
    tests_run = "tests run" in issue_text.lower() or "pytest" in issue_text.lower()

    overlap = keyword_overlap(title + "\n" + issue_text, filenames + "\n" + patch_text)

    # issue_relevance estimates whether the natural-language problem statement is usable.
    # Linked issue phrases, test commands, and lexical overlap with touched files all raise confidence.
    issue_relevance = 1.2
    issue_relevance += min(len(issue_text) / 500.0, 1.2)
    issue_relevance += 0.8 if issue_link else 0.0
    issue_relevance += 0.6 if tests_run else 0.0
    issue_relevance += min(overlap * 6.0, 1.4)
    issue_relevance = clamp_score(issue_relevance)

    # code_existence estimates whether the row has enough actual patch signal to train on.
    # It rewards non-empty patches, multiple files/hunks, and explicit test/fix split.
    code_existence = 1.0
    code_existence += 0.8 if file_count > 0 else 0.0
    code_existence += 0.7 if total_chars >= 120 else 0.0
    code_existence += min(file_count / 4.0, 1.0)
    code_existence += min(hunk_count / 6.0, 0.8)
    code_existence += 0.4 if fix_patch else 0.0
    code_existence += 0.3 if test_patch else 0.0
    code_existence = clamp_score(code_existence)

    # baseline_difficulty is not "quality" alone; it tries to keep samples non-trivial.
    # Multi-file, longer, multi-hunk PRs are harder but still bounded by upstream filters.
    baseline_difficulty = 1.0
    baseline_difficulty += min(changed_files / 4.0, 1.4)
    baseline_difficulty += min(total_chars / 1800.0, 1.2)
    baseline_difficulty += min(hunk_count / 8.0, 0.8)
    baseline_difficulty += min((comments + review_comments) / 4.0, 0.4)
    baseline_difficulty += min(commits / 4.0, 0.4)
    baseline_difficulty = clamp_score(baseline_difficulty)

    rationales = []
    if issue_link:
        rationales.append("issue text has explicit linked-issue signal")
    if tests_run:
        rationales.append("PR body includes test execution evidence")
    if test_patch and fix_patch:
        rationales.append("sample contains both test and fix patches")
    if changed_files >= 3 or hunk_count >= 4:
        rationales.append("patch spans multiple files or hunks")
    if not rationales:
        rationales.append("scored via deterministic checklist fallback")

    return (
        {
            "issue_relevance": issue_relevance,
            "code_existence": code_existence,
            "baseline_difficulty": baseline_difficulty,
        },
        rationales,
    )


def build_llm_messages(obj: Dict) -> List[Dict[str, str]]:
    """Build the prompt for an optional LLM quality judge."""
    files = extract_files(obj)
    snippet = []
    for f in files[:6]:
        name = safe_text(f.get("filename"))
        patch = shorten(safe_text(f.get("patch")), 1200)
        if name and patch:
            snippet.append(f"FILE: {name}\n{patch}")
    prompt = {
        # Keep the judge prompt compact; only file snippets and issue text are needed for scoring.
        "repo": obj.get("repo"),
        "pr_number": obj.get("pr_number"),
        "title": safe_text(obj.get("title")),
        "instruction": safe_text(obj.get("instruction")),
        "issue_text": shorten(extract_issue_text(obj), 2400),
        "patch_snippets": snippet,
    }
    return [
        {
            "role": "system",
            "content": (
                "You are a strict dataset judge for code-repair training data. "
                "Score each sample on three dimensions from 1.0 to 5.0: "
                "issue_relevance, code_existence, baseline_difficulty. "
                "Return JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                "Evaluate the sample and return JSON with keys: "
                "issue_relevance, code_existence, baseline_difficulty, rationale.\n\n"
                f"{json.dumps(prompt, ensure_ascii=False, indent=2)}"
            ),
        },
    ]


def llm_dimensions(
    obj: Dict,
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout_sec: int,
) -> Tuple[Dict[str, float], List[str]]:
    """Call an OpenAI-compatible judge and parse its JSON score output."""
    content = openai_compatible_chat(
        base_url=base_url,
        api_key=api_key,
        model=model,
        messages=build_llm_messages(obj),
        temperature=0.0,
        max_tokens=500,
        timeout_sec=timeout_sec,
    )
    parsed = extract_json_object(content)
    if parsed is None:
        # Explicit failure is better than silently accepting malformed judge text.
        raise RuntimeError(f"failed to parse model response as JSON: {content[:300]}")

    dims = {
        "issue_relevance": clamp_score(float(parsed["issue_relevance"])),
        "code_existence": clamp_score(float(parsed["code_existence"])),
        "baseline_difficulty": clamp_score(float(parsed["baseline_difficulty"])),
    }
    rationale = parsed.get("rationale")
    if isinstance(rationale, list):
        reasons = [safe_text(x) for x in rationale if safe_text(x)]
    else:
        reasons = [safe_text(rationale)] if safe_text(rationale) else []
    if not reasons:
        reasons = ["judged by LLM backend"]
    return dims, reasons


def overall_score(dimensions: Dict[str, float], weights: Dict[str, float]) -> float:
    """Combine dimension scores into one thresholdable quality score."""
    score = (
        dimensions["issue_relevance"] * weights.get("issue_relevance", 0.4)
        + dimensions["code_existence"] * weights.get("code_existence", 0.35)
        + dimensions["baseline_difficulty"] * weights.get("baseline_difficulty", 0.25)
    )
    return round(score, 4)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score patch pairs or raw PR rows with Day 4 checklist dimensions")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--filtered-output", type=str, default="")
    ap.add_argument("--judge-backend", choices=("heuristic", "openai"), default="heuristic")
    ap.add_argument("--model", type=str, default=os.environ.get("JUDGE_MODEL", ""))
    ap.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL", ""))
    ap.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    ap.add_argument("--timeout-sec", type=int, default=120)
    ap.add_argument("--min-overall", type=float, default=3.2)
    ap.add_argument("--min-issue-relevance", type=float, default=2.8)
    ap.add_argument("--min-code-existence", type=float, default=3.0)
    ap.add_argument("--llm-fallback-to-heuristic", action="store_true")
    ap.add_argument("--weight-issue-relevance", type=float, default=0.4)
    ap.add_argument("--weight-code-existence", type=float, default=0.35)
    ap.add_argument("--weight-baseline-difficulty", type=float, default=0.25)
    args = ap.parse_args()

    score_weights = {
        # Expose weights as CLI flags so dataset curation can be adjusted without code changes.
        "issue_relevance": args.weight_issue_relevance,
        "code_existence": args.weight_code_existence,
        "baseline_difficulty": args.weight_baseline_difficulty,
    }

    ensure_parent_dir(args.output)
    if args.filtered_output:
        ensure_parent_dir(args.filtered_output)

    llm_api_key = ""
    if args.judge_backend == "openai":
        # OpenAI-compatible means this also works with local vLLM/SGLang/LiteLLM endpoints.
        llm_api_key = load_api_key(args.api_key_env)
        if not args.model:
            raise ValueError("--model or JUDGE_MODEL is required for openai backend")
        if not args.base_url:
            raise ValueError("--base-url or OPENAI_BASE_URL is required for openai backend")

    kept = 0
    total = 0
    llm_used = 0
    heuristic_used = 0

    filtered_fp = open(args.filtered_output, "w", encoding="utf-8") if args.filtered_output else None
    try:
        with open(args.output, "w", encoding="utf-8") as out:
            for obj in iter_jsonl(args.input):
                total += 1
                try:
                    if args.judge_backend == "openai":
                        # LLM judge is more semantic but slower/costlier and can fail parsing.
                        dims, reasons = llm_dimensions(
                            obj,
                            base_url=args.base_url,
                            api_key=llm_api_key,
                            model=args.model,
                            timeout_sec=args.timeout_sec,
                        )
                        backend = "openai"
                        llm_used += 1
                    else:
                        # Heuristic judge is deterministic and cheap; good for large first-pass filtering.
                        dims, reasons = heuristic_dimensions(obj)
                        backend = "heuristic"
                        heuristic_used += 1
                except Exception as e:
                    if not args.llm_fallback_to_heuristic:
                        raise
                    # Fallback keeps long jobs from failing because a single judge request failed.
                    dims, reasons = heuristic_dimensions(obj)
                    backend = "heuristic_fallback"
                    heuristic_used += 1
                    reasons.append(f"llm_failed={type(e).__name__}")

                score = overall_score(dims, score_weights)
                keep = (
                    # A row must pass both overall and key dimension thresholds.
                    # This prevents a large patch with no issue signal from slipping through.
                    score >= args.min_overall
                    and dims["issue_relevance"] >= args.min_issue_relevance
                    and dims["code_existence"] >= args.min_code_existence
                )
                if keep:
                    kept += 1

                row = dict(obj)
                if "score" in row and "legacy_score" not in row:
                    # Preserve upstream scores if this script overwrites `score`.
                    row["legacy_score"] = row["score"]
                row["score"] = score
                row["keep"] = keep
                row["quality_dimensions"] = dims
                row["quality_judge"] = {
                    "backend": backend,
                    "rationale": reasons,
                    "thresholds": {
                        "min_overall": args.min_overall,
                        "min_issue_relevance": args.min_issue_relevance,
                        "min_code_existence": args.min_code_existence,
                    },
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                if keep and filtered_fp is not None:
                    filtered_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        if filtered_fp is not None:
            filtered_fp.close()

    keep_rate = 0.0 if total == 0 else kept / total
    print(
        "[done] "
        f"total={total} kept={kept} keep_rate={keep_rate:.3f} "
        f"llm_used={llm_used} heuristic_used={heuristic_used} output={args.output}"
    )
    print(
        f"  score_weights: issue_relevance={score_weights['issue_relevance']}, "
        f"code_existence={score_weights['code_existence']}, "
        f"baseline_difficulty={score_weights['baseline_difficulty']}"
    )


if __name__ == "__main__":
    main()
