#!/usr/bin/env python3
"""Download public code-instruction data to local JSONL for SFT preparation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from simple_training_utils import resolve_path


DEFAULT_DATASET = "ise-uiuc/Magicoder-OSS-Instruct-75K"
DEFAULT_OUTPUT = "./datasets/magicoder_oss_python_raw.jsonl"


def keep_row(row: dict[str, Any], language: str | None) -> bool:
    if not language:
        return True
    row_lang = str(row.get("lang") or row.get("language") or "").strip().lower()
    return row_lang == language.strip().lower()


def project_row(row: dict[str, Any], source_name: str) -> dict[str, Any]:
    """Keep the original useful fields while exposing common SFT field names."""
    prompt = row.get("problem") or row.get("instruction") or row.get("prompt") or row.get("question")
    response = row.get("solution") or row.get("output") or row.get("response") or row.get("answer")
    task_id = row.get("task_id") or row.get("index") or row.get("raw_index") or row.get("id")
    return {
        "instruction": str(prompt or "").strip(),
        "input": str(row.get("input") or "").strip(),
        "output": str(response or "").strip(),
        "source": source_name,
        "task_id": f"{source_name}_{task_id}" if task_id is not None else None,
        "meta": {
            "dataset": source_name,
            "lang": row.get("lang") or row.get("language"),
            "raw_index": row.get("raw_index"),
            "index": row.get("index"),
        },
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public code SFT data from Hugging Face datasets")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--language", default="python", help="Filter by lang/language field; empty disables filtering")
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--streaming", action="store_true", default=True)
    parser.add_argument("--no-streaming", dest="streaming", action="store_false")
    args = parser.parse_args()

    from datasets import load_dataset

    output_path = resolve_path(args.output)
    if output_path is None:
        raise ValueError("--output is required")

    source_name = args.dataset.split("/")[-1].replace("-", "_").lower()
    language = args.language or None
    dataset = load_dataset(args.dataset, split=args.split, streaming=bool(args.streaming))

    rows: list[dict[str, Any]] = []
    scanned = 0
    skipped_language = 0
    skipped_empty = 0
    for raw in dataset:
        scanned += 1
        if not isinstance(raw, dict):
            skipped_empty += 1
            continue
        if not keep_row(raw, language):
            skipped_language += 1
            continue
        row = project_row(raw, source_name)
        if not row["instruction"] or not row["output"]:
            skipped_empty += 1
            continue
        rows.append(row)
        if args.limit and len(rows) >= args.limit:
            break

    write_jsonl(output_path, rows)
    print("Downloaded public code SFT source")
    print(f"  dataset: {args.dataset} [{args.split}]")
    print(f"  language: {language or 'all'}")
    print(f"  output: {output_path} ({len(rows)} samples)")
    print(f"  scanned: {scanned}")
    print(f"  skipped_language: {skipped_language}")
    print(f"  skipped_empty: {skipped_empty}")


if __name__ == "__main__":
    main()
