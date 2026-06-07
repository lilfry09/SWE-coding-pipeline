#!/usr/bin/env python3
"""Day 9 curator: keep samples in the target rollout success-rate band."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Dict, List

from pipeline_utils import ensure_parent_dir, iter_jsonl, safe_text


SUCCESS_KEYS = ("success", "passed", "solved")


def row_success(row: Dict) -> bool | None:
    for key in SUCCESS_KEYS:
        value = row.get(key)
        if isinstance(value, bool):
            return value
    verdict = row.get("verdict") or row.get("status")
    if isinstance(verdict, str):
        lower = verdict.strip().lower()
        if lower in {"success", "passed", "solved"}:
            return True
        if lower in {"failed", "error", "unsolved"}:
            return False
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate tasks by rollout success-rate band")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--summary-output", type=str, default="")
    ap.add_argument("--min-pass-rate", type=float, default=0.30)
    ap.add_argument("--max-pass-rate", type=float, default=0.70)
    ap.add_argument("--min-attempts", type=int, default=2)
    args = ap.parse_args()

    ensure_parent_dir(args.output)
    if args.summary_output:
        ensure_parent_dir(args.summary_output)

    grouped: Dict[str, List[Dict]] = defaultdict(list)
    first_row: Dict[str, Dict] = {}
    for row in iter_jsonl(args.input):
        uid = safe_text(row.get("id"))
        if not uid:
            continue
        grouped[uid].append(row)
        if uid not in first_row:
            first_row[uid] = row

    kept = 0
    total = 0
    summary_fp = open(args.summary_output, "w", encoding="utf-8") if args.summary_output else None
    try:
        with open(args.output, "w", encoding="utf-8") as out:
            for uid, rows in grouped.items():
                total += 1
                verdicts = [row_success(row) for row in rows]
                verdicts = [v for v in verdicts if v is not None]
                if len(verdicts) < args.min_attempts:
                    pass_rate = None
                else:
                    pass_rate = sum(1 for v in verdicts if v) / len(verdicts)

                keep = (
                    pass_rate is not None
                    and args.min_pass_rate <= pass_rate <= args.max_pass_rate
                )
                summary = {
                    "id": uid,
                    "attempts": len(verdicts),
                    "pass_rate": pass_rate,
                    "keep": keep,
                }
                if summary_fp is not None:
                    summary_fp.write(json.dumps(summary, ensure_ascii=False) + "\n")
                if not keep:
                    continue

                base = dict(first_row[uid])
                base["difficulty_curation"] = {
                    "pass_rate": round(pass_rate or 0.0, 4),
                    "attempts": len(verdicts),
                    "min_pass_rate": args.min_pass_rate,
                    "max_pass_rate": args.max_pass_rate,
                }
                out.write(json.dumps(base, ensure_ascii=False) + "\n")
                kept += 1
    finally:
        if summary_fp is not None:
            summary_fp.close()

    print(f"[done] total={total} kept={kept} output={args.output}")


if __name__ == "__main__":
    main()
