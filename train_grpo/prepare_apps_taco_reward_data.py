#!/usr/bin/env python3
"""Prepare decontaminated APPS+TACO function-style reward data for GRPO."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from simple_training_utils import split_train_val, write_jsonl


if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)


IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]+|\d+")
BAD_PROMPT_PATTERNS = (
    "interactive problem",
    "standard input",
    "standard output",
    "read from input",
    "print the answer",
)


def parse_json_maybe(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return None
    return value


def normalize_text(text: str) -> str:
    return " ".join(TOKEN_RE.findall(text.lower()))


def token_set(text: str) -> set[str]:
    return set(normalize_text(text).split())


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def repr_python(value: Any) -> str:
    return repr(value)


def call_args(raw_input: Any) -> list[Any]:
    if isinstance(raw_input, (list, tuple)):
        return list(raw_input)
    return [raw_input]


def normalize_expected(source: str, output: Any) -> Any:
    # APPS/TACO 的 function-call 数据经常把返回值包一层 list。
    # 这里把单元素包装拆掉，才能生成形如 assert f(x) == y 的可执行测试。
    # Function-style APPS/TACO often wrap return values as a single-element list.
    # If the true expected value is itself a list, it is normally stored as [[...]].
    if source in {"apps", "taco"} and isinstance(output, list) and len(output) == 1:
        return output[0]
    return output


def build_assert(fn_name: str, raw_input: Any, expected: Any) -> str | None:
    # 把原始 input/output 转成 Python assert，这是 executable reward 的最小单元。
    args = call_args(raw_input)
    try:
        args_text = ", ".join(repr_python(arg) for arg in args)
        expected_text = repr_python(expected)
    except Exception:
        return None
    return f"assert {fn_name}({args_text}) == {expected_text}"


def build_prompt(*, question: str, entry_point: str, public_tests: list[str]) -> str:
    # public tests 会放进 prompt，帮助模型理解输入输出格式；
    # plus tests 不放进 prompt，只在 reward 执行时使用，用来检查泛化。
    lines = [
        "Solve the following Python programming task.",
        "Return only a complete Python solution.",
        "",
        "Task:",
        question.strip(),
        "",
        f"Required entry point: `{entry_point}`",
        "",
        "Visible tests:",
    ]
    lines.extend(public_tests)
    return "\n".join(lines).strip()


def split_tests(
    tests: list[str],
    *,
    rng: random.Random,
    public_count: int,
    plus_count: int,
) -> tuple[list[str], list[str]]:
    # 面试重点：同一道题拆成 visible public tests 和 hidden plus tests。
    # 这样能区分“拟合可见样例”和“通过隐藏测试”。
    shuffled = list(dict.fromkeys(test for test in tests if test.strip()))
    rng.shuffle(shuffled)
    public = shuffled[:public_count]
    plus = shuffled[public_count : public_count + plus_count]
    return public, plus


def is_bad_prompt(question: str) -> bool:
    lowered = question.lower()
    return any(pattern in lowered for pattern in BAD_PROMPT_PATTERNS)


def load_evalplus_decontam_refs() -> tuple[set[str], list[set[str]]]:
    # 为了避免 reward 数据和 EvalPlus 评测污染，这里加载 EvalPlus 的
    # entry point 与文本 token 集，后面做函数名重合和文本相似度过滤。
    try:
        from evalplus.data import get_human_eval_plus, get_mbpp_plus
    except Exception:
        return set(), []

    entry_points: set[str] = set()
    texts: list[set[str]] = []
    for getter in (get_human_eval_plus, get_mbpp_plus):
        for item in getter().values():
            entry = str(item.get("entry_point") or "").strip()
            if entry:
                entry_points.add(entry)
            text = "\n".join(
                str(item.get(key) or "")
                for key in ("prompt", "contract", "assertion", "canonical_solution")
            )
            tokens = token_set(text)
            if tokens:
                texts.append(tokens)
    return entry_points, texts


def is_decontaminated(
    *,
    question: str,
    entry_point: str,
    evalplus_entry_points: set[str],
    evalplus_token_sets: list[set[str]],
    similarity_threshold: float,
    reject_entry_point_overlap: bool,
) -> tuple[bool, str | None]:
    # 去污染不是宣称“绝对无污染”，而是做一层可复查的工程过滤：
    # 先拒绝 entry_point 重合，再拒绝和 EvalPlus 文本过近的题目。
    if reject_entry_point_overlap and entry_point in evalplus_entry_points:
        return False, "entry_point_overlap"
    tokens = token_set(question)
    if tokens and evalplus_token_sets:
        max_sim = max(jaccard(tokens, ref) for ref in evalplus_token_sets)
        if max_sim >= similarity_threshold:
            return False, f"text_similarity:{max_sim:.3f}"
    return True, None


def normalize_function_row(
    *,
    row: dict[str, Any],
    source: str,
    source_id: str,
    difficulty: str,
    public_count: int,
    plus_count: int,
    min_total_tests: int,
    rng: random.Random,
) -> tuple[dict[str, Any] | None, str | None]:
    # 面试锚点：把 APPS/TACO 原始行统一成 GRPO 可用的 function-style reward task。
    # 输出字段包括 prompt、entry_point、public_tests、plus_tests 和 source metadata。
    question = str(row.get("question") or "").strip()
    if not question:
        return None, "empty_question"
    if is_bad_prompt(question):
        return None, "stdin_or_interactive"

    input_output = parse_json_maybe(row.get("input_output"))
    if not isinstance(input_output, dict):
        return None, "bad_input_output"
    entry_point = str(input_output.get("fn_name") or "").strip()
    if not entry_point or not IDENTIFIER_RE.match(entry_point):
        return None, "missing_fn_name"

    inputs = input_output.get("inputs")
    outputs = input_output.get("outputs")
    if not isinstance(inputs, list) or not isinstance(outputs, list):
        return None, "bad_tests"

    tests: list[str] = []
    for raw_input, raw_output in zip(inputs, outputs):
        expected = normalize_expected(source, raw_output)
        test = build_assert(entry_point, raw_input, expected)
        if test:
            tests.append(test)
    if len(tests) < min_total_tests:
        return None, "too_few_tests"

    public_tests, plus_tests = split_tests(
        tests,
        rng=rng,
        public_count=public_count,
        plus_count=plus_count,
    )
    if len(public_tests) < public_count or len(plus_tests) < min(plus_count, min_total_tests - public_count):
        return None, "too_few_split_tests"

    task_id = f"{source}:{source_id}"
    return {
        "task_id": task_id,
        "prompt": build_prompt(question=question, entry_point=entry_point, public_tests=public_tests),
        "entry_point": entry_point,
        "public_tests": public_tests,
        "plus_tests": plus_tests,
        "source": source,
        "difficulty": difficulty,
        "metadata": {
            "url": row.get("url"),
            "name": row.get("name"),
            "raw_source_id": source_id,
        },
    }, None


def iter_apps_rows(apps_jsonl: Path) -> Iterable[dict[str, Any]]:
    with apps_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def iter_taco_rows(parquet_paths: list[Path]) -> Iterable[dict[str, Any]]:
    import pandas as pd

    for path in parquet_paths:
        frame = pd.read_parquet(path)
        for _, row in frame.iterrows():
            yield row.to_dict()


def resolve_hf_inputs(args: argparse.Namespace) -> tuple[Path, list[Path]]:
    from huggingface_hub import hf_hub_download, list_repo_files

    apps_path = Path(args.apps_jsonl) if args.apps_jsonl else Path(
        hf_hub_download("codeparrot/apps", "train.jsonl", repo_type="dataset")
    )

    if args.taco_parquet:
        taco_paths = sorted(Path(item) for item in args.taco_parquet)
    else:
        files = [
            file
            for file in list_repo_files("BAAI/TACO", repo_type="dataset")
            if file.startswith("ALL/train-") and file.endswith(".parquet")
        ]
        if args.max_taco_shards:
            files = files[: args.max_taco_shards]
        taco_paths = [
            Path(hf_hub_download("BAAI/TACO", file, repo_type="dataset"))
            for file in sorted(files)
        ]
    return apps_path, taco_paths


def collect_source_records(
    *,
    rows: Iterable[dict[str, Any]],
    source: str,
    allowed_difficulties: set[str],
    target_count: int,
    scan_limit: int | None,
    args: argparse.Namespace,
    evalplus_entry_points: set[str],
    evalplus_token_sets: list[set[str]],
    seed_offset: int,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    # 从单个来源扫描数据：难度过滤 -> function-style 归一化 -> EvalPlus 去污染。
    # stats 会保留每个过滤原因，方便在汇报里解释 reward 数据怎么来的。
    records: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    for index, row in enumerate(rows):
        if scan_limit and index >= scan_limit:
            break
        difficulty = str(row.get("difficulty") or "").strip()
        if allowed_difficulties and difficulty not in allowed_difficulties:
            stats["difficulty"] += 1
            continue
        source_id = str(row.get("id") if source == "apps" else row.get("url") or row.get("name") or index)
        rng = random.Random(args.seed + seed_offset + index)
        record, reason = normalize_function_row(
            row=row,
            source=source,
            source_id=source_id,
            difficulty=difficulty,
            public_count=args.public_tests,
            plus_count=args.plus_tests,
            min_total_tests=args.min_total_tests,
            rng=rng,
        )
        if record is None:
            stats[reason or "filtered"] += 1
            continue
        ok, decontam_reason = is_decontaminated(
            question=str(row.get("question") or ""),
            entry_point=str(record["entry_point"]),
            evalplus_entry_points=evalplus_entry_points,
            evalplus_token_sets=evalplus_token_sets,
            similarity_threshold=args.similarity_threshold,
            reject_entry_point_overlap=not args.allow_evalplus_entry_point_overlap,
        )
        if not ok:
            stats[decontam_reason or "decontam"] += 1
            continue
        records.append(record)
        stats["kept"] += 1
        if len(records) >= target_count:
            break
    return records, stats


def parse_csv_set(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare APPS+TACO external executable reward data")
    parser.add_argument("--target-total", type=int, default=1000)
    parser.add_argument("--apps-ratio", type=float, default=0.60)
    parser.add_argument("--taco-ratio", type=float, default=0.30)
    parser.add_argument("--apps-jsonl", default=None)
    parser.add_argument("--taco-parquet", action="append", default=None)
    parser.add_argument("--max-apps-scan", type=int, default=None)
    parser.add_argument("--max-taco-scan", type=int, default=None)
    parser.add_argument("--max-taco-shards", type=int, default=None)
    parser.add_argument("--apps-difficulties", default="introductory,interview")
    parser.add_argument("--taco-difficulties", default="EASY,MEDIUM")
    parser.add_argument("--public-tests", type=int, default=3)
    parser.add_argument("--plus-tests", type=int, default=20)
    parser.add_argument("--min-total-tests", type=int, default=13)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--similarity-threshold", type=float, default=0.62)
    parser.add_argument("--allow-evalplus-entry-point-overlap", action="store_true")
    parser.add_argument("--raw-output", default="./datasets/code_exec_external_apps_taco_raw.jsonl")
    parser.add_argument("--train-output", default="./datasets/code_exec_external_apps_taco_train.jsonl")
    parser.add_argument("--val-output", default="./datasets/code_exec_external_apps_taco_val.jsonl")
    args = parser.parse_args()

    ratio_sum = args.apps_ratio + args.taco_ratio
    if ratio_sum <= 0:
        raise ValueError("At least one source ratio must be positive")
    # 这里控制 APPS/TACO 的混合比例。外部分布 reward 不追求贴近 EvalPlus，
    # 而是希望提供更高难度、更有测试信号的 executable tasks。
    apps_target = round(args.target_total * args.apps_ratio / ratio_sum)
    taco_target = args.target_total - apps_target

    apps_path, taco_paths = resolve_hf_inputs(args)
    evalplus_entry_points, evalplus_token_sets = load_evalplus_decontam_refs()

    apps_records, apps_stats = collect_source_records(
        rows=iter_apps_rows(apps_path),
        source="apps",
        allowed_difficulties=parse_csv_set(args.apps_difficulties),
        target_count=apps_target,
        scan_limit=args.max_apps_scan,
        args=args,
        evalplus_entry_points=evalplus_entry_points,
        evalplus_token_sets=evalplus_token_sets,
        seed_offset=100_000,
    )
    taco_records, taco_stats = collect_source_records(
        rows=iter_taco_rows(taco_paths),
        source="taco",
        allowed_difficulties=parse_csv_set(args.taco_difficulties),
        target_count=taco_target,
        scan_limit=args.max_taco_scan,
        args=args,
        evalplus_entry_points=evalplus_entry_points,
        evalplus_token_sets=evalplus_token_sets,
        seed_offset=200_000,
    )

    records = apps_records + taco_records
    rng = random.Random(args.seed)
    rng.shuffle(records)
    train_records, val_records = split_train_val(records, seed=args.seed, val_ratio=args.val_ratio)

    write_jsonl(args.raw_output, records)
    write_jsonl(args.train_output, train_records)
    write_jsonl(args.val_output, val_records)

    print("Prepared APPS+TACO external reward data")
    print(f"  APPS path: {apps_path}")
    print(f"  TACO shards: {len(taco_paths)}")
    print(f"  target_total: {args.target_total} (apps={apps_target}, taco={taco_target})")
    print(f"  kept_total: {len(records)} (apps={len(apps_records)}, taco={len(taco_records)})")
    print(f"  train_output: {Path(args.train_output).resolve()} ({len(train_records)} samples)")
    print(f"  val_output: {Path(args.val_output).resolve()} ({len(val_records)} samples)")
    print(f"  raw_output: {Path(args.raw_output).resolve()} ({len(records)} samples)")
    print(f"  APPS filter stats: {dict(apps_stats)}")
    print(f"  TACO filter stats: {dict(taco_stats)}")


if __name__ == "__main__":
    main()
