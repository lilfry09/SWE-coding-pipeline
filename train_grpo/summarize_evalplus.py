#!/usr/bin/env python3
"""Summarize EvalPlus logs and direct-code sample quality."""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


PASS_RE = re.compile(r"^(?P<name>humaneval\+?|mbpp\+?).*?\npass@1:\s*(?P<score>[0-9.]+)", re.MULTILINE)


def parse_eval_log(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    return {match.group("name"): float(match.group("score")) for match in PASS_RE.finditer(text)}


def sample_quality(path: Path) -> dict[str, Any]:
    stats: Counter[str] = Counter()
    if not path.exists():
        return {"num_samples": 0}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            code = str(row.get("solution") or row.get("completion") or "")
            stats["num_samples"] += 1
            try:
                tree = ast.parse(code)
                stats["compile_ok"] += 1
                for node in tree.body:
                    if isinstance(node, ast.Assert):
                        stats["top_level_asserts"] += 1
                    if (
                        isinstance(node, ast.Expr)
                        and isinstance(node.value, ast.Call)
                        and getattr(node.value.func, "id", None) == "print"
                    ):
                        stats["top_level_prints"] += 1
            except SyntaxError:
                stats["compile_error"] += 1
            if "```" in code:
                stats["markdown"] += 1
            if re.search(r"\bassert\s+isinstance\s*\(|\braise\s+(?:ValueError|TypeError|AssertionError)\b", code):
                stats["defensive_checks"] += 1
    total = stats["num_samples"]
    return {
        "num_samples": total,
        "compile_rate": stats["compile_ok"] / total if total else 0.0,
        "compile_error": stats["compile_error"],
        "markdown": stats["markdown"],
        "defensive_checks": stats["defensive_checks"],
        "top_level_asserts": stats["top_level_asserts"],
        "top_level_prints": stats["top_level_prints"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize an EvalPlus run directory")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    summary = {
        "run_dir": str(run_dir),
        "model_path": args.model_path,
        "benchmarks": {
            "humaneval": {
                "scores": parse_eval_log(run_dir / "humaneval.eval.log"),
                "quality": sample_quality(run_dir / "humaneval_samples.jsonl"),
            },
            "mbpp": {
                "scores": parse_eval_log(run_dir / "mbpp.eval.log"),
                "quality": sample_quality(run_dir / "mbpp_samples.jsonl"),
            },
        },
    }
    output_path = Path(args.output or run_dir / "evalplus_summary.json").resolve()
    output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Summary: {output_path}")


if __name__ == "__main__":
    main()
