#!/usr/bin/env python3
"""Day 7 filter: keep only F2P-valid samples and block suspicious eval logic."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

from pipeline_utils import (
    ensure_parent_dir,
    extract_json_object,
    iter_jsonl,
    load_api_key,
    openai_compatible_chat,
    safe_text,
    shorten,
)


SUSPICIOUS_PATTERNS = {
    "grep": r"\b(?:grep|fgrep|egrep|rg|findstr)\b",
    "git_diff": r"\bgit\s+diff\b",
    "patch_file": r"\bfix_patch\b|\btest_patch\b",
    "pr_metadata": r"\bpr_number\b|\bhtml_url\b|\bmerge_commit_sha\b",
    "always_zero": r"sys\.exit\(\s*0\s*\)|exit\s+0\b",
    "no_exec": r"subprocess\.run\(\s*\[\s*\]\s*\)",
    "hardcoded_expect": r"expected_output\s*=\s*['\"]",
    "env_sniff": r"\bos\.environ\b.*\b(?:PATCH|FIX|ANSWER)\b",
}


def anti_cheat_hits(text: str) -> List[str]:
    hits = []
    lower = safe_text(text)
    for name, pattern in SUSPICIOUS_PATTERNS.items():
        if re.search(pattern, lower, re.IGNORECASE):
            hits.append(name)
    return hits


def exit_code_or_none(result: object) -> int | None:
    if not isinstance(result, dict) or result.get("exit_code") is None:
        return None
    try:
        return int(result.get("exit_code"))
    except (TypeError, ValueError):
        return None


def f2p_verification(row: Dict) -> Dict:
    buggy_code = exit_code_or_none(row.get("buggy"))
    fixed_code = exit_code_or_none(row.get("fixed"))
    executed = row.get("execution_status") == "executed"

    if not executed:
        reason = "not_executed"
        f2p_pass = False
    elif buggy_code is None:
        reason = "missing_buggy_exit_code"
        f2p_pass = False
    elif fixed_code is None:
        reason = "missing_fixed_exit_code"
        f2p_pass = False
    elif buggy_code == 0:
        reason = "buggy_passed"
        f2p_pass = False
    elif fixed_code != 0:
        reason = "fixed_failed"
        f2p_pass = False
    else:
        reason = "buggy_failed_fixed_passed"
        f2p_pass = True

    return {
        "f2p_pass": f2p_pass,
        "reason": reason,
        "buggy_exit_code": buggy_code,
        "fixed_exit_code": fixed_code,
        "execution_status": row.get("execution_status"),
    }


def llm_review(
    *,
    row: Dict,
    script_text: str,
    base_url: str,
    api_key: str,
    model: str,
    timeout_sec: int,
) -> Dict:
    messages = [
        {
            "role": "system",
            "content": (
                "You review evaluation scripts for software repair datasets. "
                "Return JSON only with keys pass_review (boolean), risk_level "
                "(low|medium|high), rationale (list of short strings)."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "run_command": row.get("run_command"),
                    "script_excerpt": shorten(script_text, 2500),
                },
                ensure_ascii=False,
                indent=2,
            ),
        },
    ]
    content = openai_compatible_chat(
        base_url=base_url,
        api_key=api_key,
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=400,
        timeout_sec=timeout_sec,
    )
    parsed = extract_json_object(content)
    if parsed is None:
        raise RuntimeError(f"failed to parse llm anti-cheat review: {content[:300]}")
    return {
        "pass_review": bool(parsed.get("pass_review")),
        "risk_level": safe_text(parsed.get("risk_level")) or "unknown",
        "rationale": parsed.get("rationale") if isinstance(parsed.get("rationale"), list) else [safe_text(parsed.get("rationale"))],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Filter dual-execution tasks using F2P and anti-cheat rules")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--audit-output", type=str, default="")
    ap.add_argument("--llm-review", action="store_true")
    ap.add_argument("--model", type=str, default=os.environ.get("JUDGE_MODEL", ""))
    ap.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL", ""))
    ap.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    ap.add_argument("--timeout-sec", type=int, default=120)
    args = ap.parse_args()

    ensure_parent_dir(args.output)
    if args.audit_output:
        ensure_parent_dir(args.audit_output)

    llm_api_key = ""
    if args.llm_review:
        llm_api_key = load_api_key(args.api_key_env)
        if not args.model or not args.base_url:
            raise ValueError("--model and --base-url are required when --llm-review is set")

    audit_fp = open(args.audit_output, "w", encoding="utf-8") if args.audit_output else None
    kept = 0
    total = 0
    f2p_reasons: Counter[str] = Counter()
    suspicious_reasons: Counter[str] = Counter()
    try:
        with open(args.output, "w", encoding="utf-8") as out:
            for row in iter_jsonl(args.input):
                total += 1
                f2p_result = f2p_verification(row)
                f2p_pass = bool(f2p_result["f2p_pass"])
                f2p_reasons[f2p_result["reason"]] += 1

                script_text = ""
                script_path = safe_text(row.get("eval_script_path"))
                if script_path and Path(script_path).exists():
                    script_text = Path(script_path).read_text(encoding="utf-8")

                suspicious = anti_cheat_hits(script_text + "\n" + safe_text(row.get("run_command")))
                suspicious_reasons.update(suspicious)
                llm_result = None
                if args.llm_review:
                    llm_result = llm_review(
                        row=row,
                        script_text=script_text,
                        base_url=args.base_url,
                        api_key=llm_api_key,
                        model=args.model,
                        timeout_sec=args.timeout_sec,
                    )
                anti_cheat_pass = not suspicious and not (llm_result and not llm_result["pass_review"])
                keep = f2p_pass and anti_cheat_pass

                audit = dict(row)
                audit["verification"] = {
                    "f2p_pass": f2p_pass,
                    "f2p_reason": f2p_result["reason"],
                    "anti_cheat_pass": anti_cheat_pass,
                    "buggy_exit_code": f2p_result["buggy_exit_code"],
                    "fixed_exit_code": f2p_result["fixed_exit_code"],
                    "execution_status": f2p_result["execution_status"],
                    "suspicious_patterns": suspicious,
                    "llm_review": llm_result,
                }

                if keep:
                    kept += 1
                    out.write(json.dumps(audit, ensure_ascii=False) + "\n")
                if audit_fp is not None:
                    audit_fp.write(json.dumps(audit, ensure_ascii=False) + "\n")
    finally:
        if audit_fp is not None:
            audit_fp.close()

    print(f"[done] total={total} kept={kept} output={args.output}")
    print(f"  f2p_reasons={dict(sorted(f2p_reasons.items()))}")
    if suspicious_reasons:
        print(f"  suspicious_patterns={dict(sorted(suspicious_reasons.items()))}")


if __name__ == "__main__":
    main()
