#!/usr/bin/env python3
"""Prepare direct-code SFT chat data from common JSONL instruction formats."""

from __future__ import annotations

import argparse
import ast
import builtins
import json
import random
import re
from pathlib import Path
from typing import Any

from simple_training_utils import load_config, resolve_path, split_train_val, write_jsonl


DEFAULT_SYSTEM_PROMPT = (
    "You are an expert competitive programmer and Python software engineer. "
    "Return only correct, executable Python code. Do not include markdown fences or explanations."
)


# 让 SFT target 尽量贴近 EvalPlus 的执行语义：允许常见标准库，
# 但过滤掉环境、网络、文件系统相关的依赖，避免训练出不可复现答案。
ALLOWED_IMPORT_ROOTS = {
    "__future__",
    "array",
    "bisect",
    "collections",
    "copy",
    "dataclasses",
    "decimal",
    "enum",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "json",
    "math",
    "operator",
    "random",
    "re",
    "statistics",
    "string",
    "sys",
    "textwrap",
    "time",
    "typing",
    "typing_extensions",
}
BUILTIN_NAMES = set(dir(builtins))


FENCED_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
CODE_START_RE = re.compile(r"^\s*(?:from\s+\S+\s+import\s+|import\s+|def\s+|class\s+|@)", re.MULTILINE)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_prompt_response(row: dict[str, Any]) -> tuple[str, str]:
    """Normalize common instruction-tuning schemas into one prompt/response pair."""
    # 公开代码数据集的字段格式不统一。这里先适配成统一的
    # prompt/assistant response，后面的清洗逻辑就不用关心原始 schema。
    if isinstance(row.get("messages"), list):
        messages = row["messages"]
        user_parts = [
            str(item.get("content", "")).strip()
            for item in messages
            if item.get("role") == "user" and str(item.get("content", "")).strip()
        ]
        assistant_parts = [
            str(item.get("content", "")).strip()
            for item in messages
            if item.get("role") == "assistant" and str(item.get("content", "")).strip()
        ]
        return "\n\n".join(user_parts).strip(), "\n\n".join(assistant_parts).strip()

    response = str(row.get("output") or row.get("response") or row.get("answer") or "").strip()
    if not response:
        return "", ""

    if row.get("instruction") is not None:
        prompt = str(row.get("instruction") or "").strip()
        input_text = str(row.get("input") or "").strip()
        if input_text:
            prompt = f"{prompt}\n\nInput:\n{input_text}".strip()
        return prompt, response

    prompt = str(row.get("prompt") or row.get("question") or "").strip()
    return prompt, response


def _compiles(code: str) -> bool:
    try:
        compile(code, "<sft-response>", "exec")
        return True
    except SyntaxError:
        return False


def _longest_compiling_prefix(code: str) -> str:
    # 很多 instruction answer 会在代码后面接解释或示例。
    # 从末尾逐行裁剪，可以保留“最长且可编译”的代码前缀。
    lines = code.strip().splitlines()
    while lines:
        candidate = "\n".join(lines).strip()
        if candidate and _compiles(candidate):
            return candidate
        lines.pop()
    return ""


def _extract_code_candidate(response: str) -> str:
    # 代码抽取顺序刻意保守：
    # 1) 优先使用可编译的 markdown Python 代码块；
    # 2) 否则从第一个像代码的行开始截取；
    # 3) 最后只保留最长可编译前缀。
    response = response.strip()
    if not response:
        return ""

    fenced_blocks = [block.strip() for block in FENCED_BLOCK_RE.findall(response) if block.strip()]
    for block in fenced_blocks:
        if _compiles(block):
            return block
    if fenced_blocks:
        best = max(fenced_blocks, key=len)
        prefix = _longest_compiling_prefix(best)
        if prefix:
            return prefix

    match = CODE_START_RE.search(response)
    if match:
        response = response[match.start() :].strip()
    return _longest_compiling_prefix(response)


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    left = test.left
    right = test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    )


def _is_top_level_print(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "print"
    )


def _is_docstring_expr(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _is_allowed_import(node: ast.stmt) -> bool:
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        if node.level and node.level > 0:
            return False
        if not node.module:
            return False
        names = [node.module]
    else:
        return False

    for name in names:
        root = name.split(".")[0]
        if root not in ALLOWED_IMPORT_ROOTS:
            return False
    return True


def _is_safe_literal_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not, ast.Invert)):
        return _is_safe_literal_expr(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op,
        (
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.FloorDiv,
            ast.Mod,
            ast.Pow,
            ast.LShift,
            ast.RShift,
            ast.BitOr,
            ast.BitAnd,
            ast.BitXor,
        ),
    ):
        return _is_safe_literal_expr(node.left) and _is_safe_literal_expr(node.right)
    if isinstance(node, ast.BoolOp):
        return all(_is_safe_literal_expr(value) for value in node.values)
    if isinstance(node, ast.Compare):
        return _is_safe_literal_expr(node.left) and all(_is_safe_literal_expr(comp) for comp in node.comparators)
    if isinstance(node, ast.IfExp):
        return (
            _is_safe_literal_expr(node.test)
            and _is_safe_literal_expr(node.body)
            and _is_safe_literal_expr(node.orelse)
        )
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_safe_literal_expr(elt) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            (key is None or _is_safe_literal_expr(key)) and _is_safe_literal_expr(value)
            for key, value in zip(node.keys, node.values)
        )
    return False


def _target_names(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for elt in target.elts:
            names.update(_target_names(elt))
        return names
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return set()


def _import_bound_names(node: ast.stmt) -> set[str]:
    names: set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            names.add(alias.asname or alias.name.split(".")[0])
    elif isinstance(node, ast.ImportFrom):
        for alias in node.names:
            if alias.name == "*":
                continue
            names.add(alias.asname or alias.name)
    return names


def _module_bound_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(_import_bound_names(node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(_target_names(target))
        elif isinstance(node, ast.AnnAssign):
            names.update(_target_names(node.target))
    return names


def _function_local_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    names = {node.name}
    args = node.args
    for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
        names.add(arg.arg)
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)

    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            names.add(child.id)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(child.name)
        elif isinstance(child, (ast.Import, ast.ImportFrom)):
            names.update(_import_bound_names(child))
        elif isinstance(child, ast.ExceptHandler) and child.name:
            names.add(child.name)
    return names


def _load_names(node: ast.AST) -> set[str]:
    return {
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
    }


def _undefined_global_names(tree: ast.Module) -> set[str]:
    # EvalPlus 会把每个答案当作独立模块执行。
    # 如果函数依赖未定义全局变量或不允许的 import，评测时大概率会失败，
    # 所以这里提前在 SFT 数据阶段过滤掉。
    module_names = _module_bound_names(tree)
    allowed = module_names | BUILTIN_NAMES
    undefined: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if not _is_allowed_import(node):
                undefined.add("<disallowed_import>")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local_names = _function_local_names(node)
            undefined.update(_load_names(node) - local_names - allowed)
        elif isinstance(node, ast.ClassDef):
            header_loads: set[str] = set()
            for item in [*node.bases, *node.decorator_list, *[keyword.value for keyword in node.keywords]]:
                header_loads.update(_load_names(item))
            undefined.update(header_loads - allowed)
    return undefined

###############################
def _is_evalplus_like_module(code: str) -> bool:
    # 这是 strict SFT 的核心过滤器。
    # 只保留“模块式答案”：import、函数/类定义、字面量常量；
    # 过滤脚本式代码、demo、隐藏运行逻辑和未解析全局依赖。
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    has_solution_def = False
    for index, node in enumerate(tree.body):
        if index == 0 and _is_docstring_expr(node):
            continue
        if _is_allowed_import(node):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            has_solution_def = True
            continue
        if isinstance(node, ast.Assign):
            if not _is_safe_literal_expr(node.value):
                return False
            continue
        if isinstance(node, ast.AnnAssign):
            if node.value is not None and not _is_safe_literal_expr(node.value):
                return False
            continue
        return False

    if not has_solution_def:
        return False
    return not _undefined_global_names(tree)


def _strip_trailing_demo_block(code: str) -> str:
    # 有些高质量答案最后会带本地 demo，例如：
    #   if __name__ == "__main__": ...
    # 或 print(...) 示例。它们不应该成为 SFT 的监督目标。
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code.strip()
    if not tree.body:
        return code.strip()

    cutoff_line: int | None = None
    has_solution_def = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            has_solution_def = True
        if _is_main_guard(node):
            cutoff_line = node.lineno
            break
        if has_solution_def and _is_top_level_print(node):
            cutoff_line = node.lineno
            break

    if cutoff_line is None:
        return code.strip()
    return "\n".join(code.splitlines()[: cutoff_line - 1]).rstrip()


def _strip_top_level_runtime_blocks(code: str) -> str:
    # 第二轮清理：即使运行型顶层语句不在结尾，也把它们移除。
    # 目标是让 target 只保留可被评测器导入/调用的定义。
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code.strip()

    remove_ranges: list[tuple[int, int]] = []
    for node in tree.body:
        if _is_main_guard(node) or _is_top_level_print(node):
            end_lineno = getattr(node, "end_lineno", node.lineno)
            remove_ranges.append((node.lineno, end_lineno))

    if not remove_ranges:
        return code.strip()

    removed_lines: set[int] = set()
    for start, end in remove_ranges:
        removed_lines.update(range(start, end + 1))
    kept = [line for lineno, line in enumerate(code.splitlines(), start=1) if lineno not in removed_lines]
    return "\n".join(kept).strip()


def clean_response_to_code(response: str, *, strict_evalplus_like: bool) -> tuple[str, str | None]:
    """Convert a mixed instruction response into a pure Python code target."""
    # 这就是 SFT 清洗的完整 contract。
    # 原始 assistant 文本 -> 抽取代码 -> 去 demo/运行块 -> 必须可编译
    # -> 可选 EvalPlus-like 严格过滤。返回的 reason 用来统计过滤原因。
    code = _extract_code_candidate(response)
    if not code:
        return "", "no_code"
    code = _strip_trailing_demo_block(code)
    code = _strip_top_level_runtime_blocks(code)
    if not code or not _compiles(code):
        return "", "syntax"
    if strict_evalplus_like and not _is_evalplus_like_module(code):
        return "", "evalplus_like"
    return code.rstrip(), None


def to_chat_record(
    row: dict[str, Any],
    system_prompt: str,
    *,
    strict_evalplus_like: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    # 清洗后写成标准 chat record，保证 SFT、后续 GRPO 和评测
    # 走同一套 tokenizer / chat template 路径。
    prompt, response = extract_prompt_response(row)
    if not prompt or not response:
        return None, "empty"
    response, reason = clean_response_to_code(response, strict_evalplus_like=strict_evalplus_like)
    if not response:
        return None, reason or "invalid"
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
        "source": row.get("source"),
        "task_id": row.get("task_id") or row.get("id"),
    }, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare direct-code SFT chat JSONL")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--input", default=None, help="Override raw SFT JSONL path")
    parser.add_argument("--train-output", default=None)
    parser.add_argument("--val-output", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Optional sample cap after shuffling")
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--no-evalplus-like-filter", action="store_true", help="Disable strict EvalPlus-like filtering")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})

    input_path = resolve_path(args.input or data_cfg.get("sft_input"))
    train_output = resolve_path(args.train_output or data_cfg.get("sft_train_output"))
    val_output = resolve_path(args.val_output or data_cfg.get("sft_val_output"))
    if input_path is None or not input_path.exists():
        raise FileNotFoundError(f"SFT input JSONL not found: {input_path}")
    if train_output is None or val_output is None:
        raise ValueError("SFT train/val output paths must be configured")

    limit = args.limit if args.limit is not None else data_cfg.get("max_sft_samples")
    val_ratio = args.val_ratio if args.val_ratio is not None else float(data_cfg.get("val_ratio", 0.05))
    seed = int(data_cfg.get("shuffle_seed", config.get("project", {}).get("seed", 42)))
    system_prompt = str(model_cfg.get("system_prompt") or DEFAULT_SYSTEM_PROMPT).strip()
    strict_evalplus_like = bool(data_cfg.get("evalplus_like_sft_filter", True)) and not args.no_evalplus_like_filter

    raw_records = read_jsonl(input_path)
    raw_records = sorted(raw_records, key=lambda item: str(item.get("task_id") or item.get("id") or json.dumps(item)[:80]))
    random.Random(seed).shuffle(raw_records)
    if limit:
        raw_records = raw_records[: int(limit)]

    prepared = []
    filter_counts: dict[str, int] = {}
    for row in raw_records:
        record, reason = to_chat_record(row, system_prompt, strict_evalplus_like=strict_evalplus_like)
        if record is None:
           
            # 例如大部分丢弃样本通常是不符合 EvalPlus-like 纯代码目标。
            filter_counts[reason or "invalid"] = filter_counts.get(reason or "invalid", 0) + 1
            continue
        prepared.append(record)
    train_records, val_records = split_train_val(prepared, seed=seed, val_ratio=val_ratio)
    write_jsonl(train_output, train_records)
    write_jsonl(val_output, val_records)

    print("Prepared direct-code SFT data")
    print(f"  input: {input_path}")
    print(f"  train_output: {train_output} ({len(train_records)} samples)")
    print(f"  val_output: {val_output} ({len(val_records)} samples)")
    print(f"  kept_total: {len(prepared)}")
    print(f"  evalplus_like_filter: {strict_evalplus_like}")
    if filter_counts:
        print(f"  filtered: {dict(sorted(filter_counts.items()))}")


if __name__ == "__main__":
    main()
