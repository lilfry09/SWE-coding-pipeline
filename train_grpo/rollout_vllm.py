#!/usr/bin/env python3
"""Generate reward-task rollouts through an OpenAI-compatible vLLM server."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
from pathlib import Path
from typing import Any

from direct_code_evalplus import call_openai_chat_completion
from simple_training_utils import build_messages, load_config, read_jsonl


def load_completed_keys(path: Path) -> set[tuple[str, int]]:
    completed: set[tuple[str, int]] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            completed.add((str(row.get("task_id")), int(row.get("sample_index", 0))))
    return completed


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_sampling_metadata(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "api_base": args.api_base,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Roll out executable reward tasks with vLLM")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--input", default="./datasets/code_exec_external_apps_taco_target400_behavior_train.jsonl")
    parser.add_argument("--output", default="./rollouts/qwen3_coder_apps_taco_rollouts.jsonl")
    parser.add_argument("--api-base", default="http://127.0.0.1:8010/v1")
    parser.add_argument("--served-model-name", default="Qwen3-Coder-30B-A3B-Instruct")
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--disable-thinking", action="store_true", help="Pass enable_thinking=False to Qwen3 chat templates")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.concurrency < 1:
        raise ValueError("--concurrency must be >= 1")

    config = load_config(args.config)
    system_prompt = str(config.get("model", {}).get("system_prompt", "")).strip()
    rows = read_jsonl(args.input)
    if args.limit is not None:
        rows = rows[: args.limit]

    output_path = Path(args.output).resolve()
    if not args.resume:
        output_path.unlink(missing_ok=True)
    completed = load_completed_keys(output_path) if args.resume else set()
    sampling = build_sampling_metadata(args)

    total = len(rows) * args.samples_per_task
    written = len(completed)

    def rollout_one(task_index: int, row: dict[str, Any], sample_index: int) -> dict[str, Any]:
        task_id = str(row.get("task_id"))
        prompt = str(row.get("prompt", ""))
        messages = build_messages(system_prompt, prompt)
        started = time.time()
        try:
            completion = call_openai_chat_completion(
                api_base=args.api_base,
                model=args.served_model_name,
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                timeout_seconds=args.timeout_seconds,
                disable_thinking=args.disable_thinking,
            )
            generation_error = ""
        except Exception as exc:
            completion = ""
            generation_error = str(exc)
        output_row = dict(row)
        output_row.update(
            {
                "completion": completion,
                "model": args.served_model_name,
                "sample_index": sample_index,
                "sampling": sampling,
                "latency_seconds": round(time.time() - started, 3),
            }
        )
        if generation_error:
            output_row["generation_error"] = generation_error
        return {
            "task_index": task_index,
            "task_id": task_id,
            "sample_index": sample_index,
            "row": output_row,
        }

    jobs: list[tuple[int, dict[str, Any], int]] = []
    for task_index, row in enumerate(rows, start=1):
        task_id = str(row.get("task_id"))
        for sample_index in range(args.samples_per_task):
            if (task_id, sample_index) in completed:
                continue
            jobs.append((task_index, row, sample_index))

    if args.concurrency == 1:
        for task_index, row, sample_index in jobs:
            task_id = str(row.get("task_id"))
            print(
                f"[{task_index}/{len(rows)}] {task_id} sample {sample_index + 1}/{args.samples_per_task}",
                flush=True,
            )
            result = rollout_one(task_index, row, sample_index)
            append_jsonl(output_path, result["row"])
            written += 1
            print(f"  wrote {written}/{total}", flush=True)
            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)
    else:
        print(f"Running {len(jobs)} rollout requests with concurrency={args.concurrency}", flush=True)
        if args.sleep_seconds > 0:
            print("--sleep-seconds is ignored when --concurrency > 1", flush=True)
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {
                executor.submit(rollout_one, task_index, row, sample_index): (task_index, row, sample_index)
                for task_index, row, sample_index in jobs
            }
            for future in as_completed(futures):
                result = future.result()
                append_jsonl(output_path, result["row"])
                written += 1
                print(
                    f"[{result['task_index']}/{len(rows)}] {result['task_id']} "
                    f"sample {result['sample_index'] + 1}/{args.samples_per_task} wrote {written}/{total}",
                    flush=True,
                )

    print(f"Wrote rollouts to {output_path}")


if __name__ == "__main__":
    main()
