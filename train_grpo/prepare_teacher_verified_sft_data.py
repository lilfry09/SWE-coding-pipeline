#!/usr/bin/env python3
"""Build direct-code SFT data from verified teacher completions."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from direct_code_evalplus import build_direct_prompt, load_evalplus_tasks
from prepare_sft_code_data import DEFAULT_SYSTEM_PROMPT, clean_response_to_code
from simple_training_utils import load_config, read_jsonl, resolve_path, split_train_val, write_jsonl


DEFAULT_TEACHER_EVALPLUS_RUN = (
    "/root/private_data/system_cache/SWEagent_related/train_grpo/evalplus_runs/"
    "qwen3_coder_30b_vllm_c4_fixed_20260511_083046"
)


def load_evalplus_result_records(run_dir: Path, system_prompt: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for dataset in ("humaneval", "mbpp"):
        result_path = run_dir / f"{dataset}_samples_eval_results.json"
        if not result_path.exists():
            continue
        tasks = {
            task["task_id"]: task
            for task in load_evalplus_tasks(dataset, include_contract=True, limit=None)
        }
        result = json.loads(result_path.read_text(encoding="utf-8"))
        eval_rows = result.get("eval", {})
        for task_id, attempts in eval_rows.items():
            task = tasks.get(task_id)
            if task is None:
                continue
            prompt = build_direct_prompt(task, dataset)
            for sample_index, attempt in enumerate(attempts):
                if attempt.get("base_status") != "pass" or attempt.get("plus_status") != "pass":
                    continue
                solution, reason = clean_response_to_code(
                    str(attempt.get("solution") or ""),
                    strict_evalplus_like=True,
                )
                if not solution:
                    continue
                records.append(
                    {
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": solution},
                        ],
                        "source": f"teacher_evalplus:{dataset}",
                        "task_id": task_id,
                        "teacher_sample_index": sample_index,
                        "verification": {
                            "type": "evalplus",
                            "base_status": attempt.get("base_status"),
                            "plus_status": attempt.get("plus_status"),
                            "clean_reason": reason,
                        },
                    }
                )
    return records


def _all_tests_pass(row: dict[str, Any]) -> bool:
    if row.get("compile_ok") is not True:
        return False
    public_total = int(row.get("public_total") or 0)
    plus_total = int(row.get("plus_total") or 0)
    public_passed = int(row.get("public_passed") or 0)
    plus_passed = int(row.get("plus_passed") or 0)
    if public_total and public_passed != public_total:
        return False
    if plus_total:
        return plus_passed == plus_total
    return public_total > 0 and public_passed == public_total


def load_scored_rollout_records(paths: list[Path], system_prompt: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Scored rollout JSONL not found: {path}")
        for row in read_jsonl(path):
            if not _all_tests_pass(row):
                continue
            prompt = str(row.get("prompt") or "").strip()
            completion = str(row.get("completion") or "").strip()
            if not prompt or not completion:
                continue
            solution, reason = clean_response_to_code(completion, strict_evalplus_like=True)
            if not solution:
                continue
            records.append(
                {
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": solution},
                    ],
                    "source": f"teacher_rollout:{row.get('source') or path.stem}",
                    "task_id": row.get("task_id"),
                    "entry_point": row.get("entry_point"),
                    "teacher_sample_index": row.get("sample_index"),
                    "verification": {
                        "type": "code_exec_reward",
                        "public_passed": row.get("public_passed"),
                        "public_total": row.get("public_total"),
                        "plus_passed": row.get("plus_passed"),
                        "plus_total": row.get("plus_total"),
                        "reward": row.get("reward"),
                        "raw_reward": row.get("raw_reward"),
                        "clean_reason": reason,
                    },
                }
            )
    return records


def dedupe_by_task(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        key = str(record.get("task_id") or json.dumps(record.get("messages", []), sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        kept.append(record)
    return kept


def sample_records(records: list[dict[str, Any]], *, limit: int | None, seed: int) -> list[dict[str, Any]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    if limit is not None:
        shuffled = shuffled[:limit]
    return shuffled


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare verified teacher direct-code SFT chat data")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--teacher-evalplus-run-dir", default=DEFAULT_TEACHER_EVALPLUS_RUN)
    parser.add_argument("--no-evalplus-teacher", action="store_true")
    parser.add_argument("--scored-rollouts", nargs="*", default=[])
    parser.add_argument("--strict-train-data", default="./datasets/code_sft_train.jsonl")
    parser.add_argument("--strict-val-data", default="./datasets/code_sft_val.jsonl")
    parser.add_argument("--train-output", required=True)
    parser.add_argument("--val-output", required=True)
    parser.add_argument("--report-output", default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--max-teacher-samples", type=int, default=None)
    parser.add_argument("--max-strict-samples", type=int, default=None)
    parser.add_argument("--strict-mix-ratio", type=float, default=0.0)
    parser.add_argument("--dedupe-by-task", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    seed = int(data_cfg.get("shuffle_seed", config.get("project", {}).get("seed", 42)))
    val_ratio = args.val_ratio if args.val_ratio is not None else float(data_cfg.get("val_ratio", 0.05))
    system_prompt = str(model_cfg.get("system_prompt") or DEFAULT_SYSTEM_PROMPT).strip()

    teacher_records: list[dict[str, Any]] = []
    if not args.no_evalplus_teacher:
        teacher_records.extend(load_evalplus_result_records(Path(args.teacher_evalplus_run_dir), system_prompt))
    rollout_paths = [Path(path).resolve() for path in args.scored_rollouts]
    if rollout_paths:
        teacher_records.extend(load_scored_rollout_records(rollout_paths, system_prompt))
    if args.dedupe_by_task:
        teacher_records = dedupe_by_task(teacher_records)
    teacher_records = sample_records(teacher_records, limit=args.max_teacher_samples, seed=seed)

    strict_records: list[dict[str, Any]] = []
    if args.strict_mix_ratio > 0:
        strict_paths = [resolve_path(args.strict_train_data), resolve_path(args.strict_val_data)]
        for path in strict_paths:
            if path and path.exists():
                strict_records.extend(read_jsonl(path))
        strict_limit = args.max_strict_samples
        if strict_limit is None:
            strict_limit = int(round(len(teacher_records) * args.strict_mix_ratio))
        strict_records = sample_records(strict_records, limit=strict_limit, seed=seed + 1)
        for record in strict_records:
            record.setdefault("source", "strict_sft_mix")

    combined = teacher_records + strict_records
    if not combined:
        raise RuntimeError("No verified teacher or strict mix records were collected.")
    random.Random(seed).shuffle(combined)
    train_records, val_records = split_train_val(combined, seed=seed, val_ratio=val_ratio)

    train_output = Path(args.train_output).resolve()
    val_output = Path(args.val_output).resolve()
    write_jsonl(train_output, train_records)
    write_jsonl(val_output, val_records)

    report = {
        "train_output": str(train_output),
        "val_output": str(val_output),
        "num_teacher_records": len(teacher_records),
        "num_strict_mix_records": len(strict_records),
        "num_combined_records": len(combined),
        "num_train_records": len(train_records),
        "num_val_records": len(val_records),
        "val_ratio": val_ratio,
        "strict_mix_ratio": args.strict_mix_ratio,
        "dedupe_by_task": bool(args.dedupe_by_task),
        "sources": {},
    }
    for record in combined:
        source = str(record.get("source") or "unknown")
        report["sources"][source] = report["sources"].get(source, 0) + 1
    report_output = Path(args.report_output).resolve() if args.report_output else train_output.with_suffix(".report.json")
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Prepared verified teacher SFT data")
    print(f"  teacher_records: {len(teacher_records)}")
    print(f"  strict_mix_records: {len(strict_records)}")
    print(f"  train_output: {train_output} ({len(train_records)} samples)")
    print(f"  val_output: {val_output} ({len(val_records)} samples)")
    print(f"  report: {report_output}")


if __name__ == "__main__":
    main()
