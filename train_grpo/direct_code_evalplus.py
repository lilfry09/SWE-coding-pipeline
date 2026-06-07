#!/usr/bin/env python3
"""Generate EvalPlus samples from a direct-code model."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from simple_training_utils import build_messages, load_config, render_messages


PLACEHOLDER_LINE = '    raise NotImplementedError("__DIRECT_CODE_PLACEHOLDER__")'
DEF_RE = re.compile(r"^(?:from\s+\S+\s+import\s+|import\s+|def\s+|class\s+)", re.MULTILINE)


def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return stripped


def load_model_and_tokenizer(model_path: str, trust_remote_code: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = Path(model_path)
    if (model_dir / "adapter_config.json").exists():
        # 评测时既支持 base 模型路径，也支持 LoRA adapter 路径。
        # 如果是 adapter，就从 adapter_config 里找到 base model 再加载 PEFT 权重。
        from peft import PeftConfig, PeftModel

        peft_config = PeftConfig.from_pretrained(model_path)
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=trust_remote_code,
            )
        except Exception as exc:
            print(f"Could not load tokenizer from adapter path {model_path}: {exc}")
            print(f"Falling back to base tokenizer: {peft_config.base_model_name_or_path}")
            tokenizer = AutoTokenizer.from_pretrained(
                peft_config.base_model_name_or_path,
                trust_remote_code=trust_remote_code,
            )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(
            peft_config.base_model_name_or_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base_model, model_path)
        return model, tokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    return model, tokenizer


def clean_contract_lines(contract: str | None) -> list[str]:
    if not contract:
        return []
    cleaned: list[str] = []
    for raw_line in contract.splitlines():
        line = raw_line.replace("# $_CONTRACT_$", "").rstrip()
        if line.strip():
            cleaned.append(f"    {line.lstrip()}")
    return cleaned


def build_humaneval_starter(task: dict[str, Any], include_contract: bool) -> str:
    # HumanEval 原始 prompt 通常已经包含函数签名；
    # 这里补一个 placeholder，让模型只需要替换/完成函数实现。
    lines = task["prompt"].rstrip("\n").splitlines()
    if include_contract:
        contract_lines = clean_contract_lines(task.get("contract"))
        if contract_lines:
            lines.append("")
            lines.extend(contract_lines)
    lines.append(PLACEHOLDER_LINE)
    return "\n".join(lines) + "\n"


def infer_positional_arity(task: dict[str, Any]) -> int:
    for key in ("base_input", "plus_input"):
        values = task.get(key) or []
        if values:
            sample = values[0]
            return len(sample) if isinstance(sample, (list, tuple)) else 1
    return 1


def infer_mbpp_argument_names(task: dict[str, Any]) -> list[str]:
    arity = max(1, infer_positional_arity(task))
    contract = str(task.get("contract") or "")
    names: list[str] = []
    for match in re.finditer(r"assert\s+isinstance\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,", contract):
        name = match.group(1)
        if name not in names:
            names.append(name)
    while len(names) < arity:
        names.append(f"arg{len(names)}")
    return names[:arity]


def build_mbpp_starter(task: dict[str, Any], include_contract: bool) -> str:
    # MBPP 没有统一 starter code，所以根据 entry_point 和 contract 推断参数名。
    # 这样 HumanEval/MBPP 都能走同一套 direct-code prompt。
    args = ", ".join(infer_mbpp_argument_names(task))
    lines = [task["prompt"].rstrip(), "", f"def {task['entry_point']}({args}):"]
    if include_contract:
        contract_lines = clean_contract_lines(task.get("contract"))
        if contract_lines:
            lines.extend(contract_lines)
    lines.append(PLACEHOLDER_LINE)
    return "\n".join(lines) + "\n"


def ensure_syntax(solution: str, entry_point: str) -> tuple[str, str]:
    # 先尝试直接编译；如果失败，再调用 EvalPlus sanitize 尝试恢复。
    # meta 里会记录 as-is / sanitized / invalid，方便分析抽取失败。
    try:
        compile(solution, "<solution>", "exec")
        return solution, "as-is"
    except SyntaxError:
        pass

    try:
        from evalplus.sanitize import sanitize as sanitize_code
    except Exception:
        return solution, "invalid"

    sanitized = sanitize_code(solution, entrypoint=entry_point).strip()
    if sanitized:
        sanitized += "\n"
        try:
            compile(sanitized, "<sanitized-solution>", "exec")
            return sanitized, "sanitized"
        except SyntaxError:
            pass
    return solution, "invalid"


def load_completed_counts(output_path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    if not output_path.exists():
        return counts
    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                counts[str(json.loads(line)["task_id"])] += 1
    return counts


def load_evalplus_tasks(dataset: str, *, include_contract: bool, limit: int | None) -> list[dict[str, Any]]:
    from evalplus.data import get_human_eval_plus, get_mbpp_plus

    if dataset == "humaneval":
        raw = list(get_human_eval_plus().values())
        tasks = [
            {
                "task_id": item["task_id"],
                "entry_point": item["entry_point"],
                "starter_code": build_humaneval_starter(item, include_contract),
                "prompt": item["prompt"],
            }
            for item in raw
        ]
    elif dataset == "mbpp":
        raw = list(get_mbpp_plus().values())
        tasks = [
            {
                "task_id": item["task_id"],
                "entry_point": item["entry_point"],
                "starter_code": build_mbpp_starter(item, include_contract),
                "prompt": item["prompt"],
                "assertion": item.get("assertion", ""),
            }
            for item in raw
        ]
    else:
        raise ValueError(f"Unsupported EvalPlus dataset: {dataset}")
    return tasks[:limit] if limit is not None else tasks


def build_direct_prompt(task: dict[str, Any], dataset: str) -> str:
    # 面试锚点：评测协议固定为“直接输出完整 Python solution file”。
    # 这样 Base/SFT/GRPO 的比较不会被 prompt 风格变化污染。
    lines = [
        "Solve the following Python programming task.",
        "Return only a complete Python solution file.",
        f"The required entry point is `{task['entry_point']}`.",
        "",
        "Starter code:",
        task["starter_code"].rstrip(),
    ]
    assertion = str(task.get("assertion") or "").strip()
    if assertion:
        lines.extend(["", "Visible checks:", assertion])
    if dataset == "humaneval":
        lines.extend(["", "Keep the function signature from the starter code."])
    return "\n".join(lines).strip()


def recover_solution(raw_output: str, starter_code: str, entry_point: str) -> tuple[str, dict[str, Any]]:
    # 从模型原始输出恢复可提交给 EvalPlus 的 solution。
    # 优先使用完整代码；如果模型只输出函数体，就填回 starter placeholder。
    cleaned = strip_code_fences(raw_output).strip()
    meta = {"raw_output": raw_output, "recovery_method": "raw"}
    if not cleaned:
        solution, syntax_fix = ensure_syntax(starter_code, entry_point)
        meta.update({"recovery_method": "starter", "syntax_fix": syntax_fix})
        return solution, meta

    candidates = [cleaned]
    match = DEF_RE.search(cleaned)
    if match and match.start() > 0:
        candidates.append(cleaned[match.start() :].strip())

    for candidate in candidates:
        code = candidate if candidate.endswith("\n") else candidate + "\n"
        solution, syntax_fix = ensure_syntax(code, entry_point)
        if syntax_fix != "invalid":
            meta["syntax_fix"] = syntax_fix
            return solution, meta

    if f"def {entry_point}(" not in cleaned and PLACEHOLDER_LINE in starter_code:
        body_lines = []
        for line in cleaned.splitlines():
            if not line.strip():
                body_lines.append("")
            elif line.startswith("    "):
                body_lines.append(line.rstrip())
            else:
                body_lines.append(f"    {line.rstrip()}")
        solution = starter_code.replace(PLACEHOLDER_LINE, "\n".join(body_lines).rstrip())
        solution, syntax_fix = ensure_syntax(solution, entry_point)
        meta.update({"recovery_method": "body", "syntax_fix": syntax_fix})
        return solution, meta

    solution, syntax_fix = ensure_syntax(starter_code, entry_point)
    meta.update({"recovery_method": "starter", "syntax_fix": syntax_fix})
    return solution, meta


def generate_text(model, tokenizer, prompt_text: str, *, max_new_tokens: int, temperature: float, top_p: float) -> str:
    import torch

    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p
    with torch.no_grad():
        outputs = model.generate(**inputs, **kwargs)
    generated = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def call_openai_chat_completion(
    *,
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout_seconds: float,
    disable_thinking: bool,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    try:
        host = urllib.parse.urlparse(api_base).hostname
        opener = None
        if host in {"127.0.0.1", "localhost", "::1"}:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        open_url = opener.open if opener is not None else urllib.request.urlopen
        with open_url(request, timeout=timeout_seconds) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI-compatible API HTTP {exc.code}: {detail}") from exc
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenAI-compatible API returned no choices: {data}")
    message = choices[0].get("message") or {}
    return str(message.get("content") or choices[0].get("text") or "").strip()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EvalPlus samples from direct-code model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", choices=["humaneval", "mbpp"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--samples-per-task", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--include-contract", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true", help="Pass enable_thinking=False to Qwen3 chat templates")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--api-base", default=None, help="OpenAI-compatible API base, e.g. http://localhost:8000/v1")
    parser.add_argument("--served-model-name", default=None, help="Model name served by the OpenAI-compatible API")
    parser.add_argument("--api-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--api-retries", type=int, default=3)
    parser.add_argument("--api-retry-sleep-seconds", type=float, default=5.0)
    parser.add_argument("--concurrency", type=int, default=1, help="Concurrent API requests. Local generation remains serial.")
    args = parser.parse_args()
    if args.concurrency < 1:
        raise ValueError("--concurrency must be >= 1")
    if args.api_retries < 0:
        raise ValueError("--api-retries must be >= 0")

    output_path = Path(args.output).resolve()
    meta_path = output_path.with_name(output_path.stem + ".meta.jsonl")
    if not args.resume:
        output_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)

    config = load_config(args.config)
    model_cfg = config.get("model", {})
    system_prompt = str(model_cfg.get("system_prompt", "")).strip()
    trust_remote_code = bool(model_cfg.get("trust_remote_code", True))
    tasks = load_evalplus_tasks(args.dataset, include_contract=args.include_contract, limit=args.limit)
    completed = load_completed_counts(output_path) if args.resume else Counter()

    use_api = bool(args.api_base)
    model = None
    tokenizer = None
    if use_api:
        served_model_name = args.served_model_name or args.model
        print(f"Using OpenAI-compatible API: {args.api_base} model={served_model_name}")
    else:
        print(f"Loading model from: {args.model}")
        model, tokenizer = load_model_and_tokenizer(args.model, trust_remote_code)
        model.eval()
        if args.concurrency > 1:
            print("--concurrency is only used with --api-base; local generation will run serially.")
    print(f"Loaded {len(tasks)} {args.dataset} tasks")

    written = sum(completed.values())
    error_count = 0

    def call_api_with_retries(messages: list[dict[str, str]]) -> tuple[str, str]:
        last_error = ""
        for attempt in range(args.api_retries + 1):
            try:
                return (
                    call_openai_chat_completion(
                        api_base=str(args.api_base),
                        model=str(args.served_model_name or args.model),
                        messages=messages,
                        max_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        timeout_seconds=args.api_timeout_seconds,
                        disable_thinking=args.disable_thinking,
                    ),
                    "",
                )
            except Exception as exc:
                last_error = str(exc)
                if attempt < args.api_retries:
                    time.sleep(args.api_retry_sleep_seconds)
        return "", last_error

    def generate_one_api(task_index: int, task: dict[str, Any], sample_index: int) -> dict[str, Any]:
        messages = build_messages(system_prompt, build_direct_prompt(task, args.dataset))
        raw_output, generation_error = call_api_with_retries(messages)
        solution, meta = recover_solution(raw_output, task["starter_code"], task["entry_point"])
        meta.update(
            {
                "task_id": task["task_id"],
                "entry_point": task["entry_point"],
                "sample_index": sample_index,
            }
        )
        if generation_error:
            meta["generation_error"] = generation_error
        return {
            "task_index": task_index,
            "task_id": task["task_id"],
            "sample_index": sample_index,
            "solution": solution,
            "meta": meta,
        }

    jobs: list[tuple[int, dict[str, Any], int]] = []
    for task_index, task in enumerate(tasks, start=1):
        already_done = completed.get(task["task_id"], 0)
        if already_done >= args.samples_per_task:
            continue
        for sample_index in range(already_done, args.samples_per_task):
            jobs.append((task_index, task, sample_index))

    if use_api and args.concurrency > 1:
        error_count = 0
        print(f"Running {len(jobs)} API generation requests with concurrency={args.concurrency}")
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {
                executor.submit(generate_one_api, task_index, task, sample_index): (task_index, task, sample_index)
                for task_index, task, sample_index in jobs
            }
            for future in as_completed(futures):
                result = future.result()
                append_jsonl(output_path, {"task_id": result["task_id"], "solution": result["solution"]})
                append_jsonl(meta_path, result["meta"])
                written += 1
                if result["meta"].get("generation_error"):
                    error_count += 1
                print(
                    f"[{result['task_index']}/{len(tasks)}] {result['task_id']} "
                    f"sample {result['sample_index'] + 1}/{args.samples_per_task} wrote {written}",
                    flush=True,
                )
        print(f"Wrote {written} samples to {output_path}")
        print(f"Saved metadata to {meta_path}")
        if error_count:
            raise SystemExit(f"{error_count} API generations failed after retries; refusing to run EvalPlus on placeholders.")
        return

    for task_index, task, sample_index in jobs:
        prompt_text = render_messages(
            tokenizer,
            build_messages(system_prompt, build_direct_prompt(task, args.dataset)),
            add_generation_prompt=True,
            enable_thinking=False if args.disable_thinking else None,
        ) if tokenizer is not None else ""
        # Qwen3 默认可能输出 <think>。--disable-thinking 会把 enable_thinking=False
        # 传给 chat template，保证 direct-code 评测只生成代码。
        messages = build_messages(system_prompt, build_direct_prompt(task, args.dataset))
        print(f"[{task_index}/{len(tasks)}] {task['task_id']} sample {sample_index + 1}/{args.samples_per_task}")
        try:
            if use_api:
                raw_output, generation_error = call_api_with_retries(messages)
            else:
                raw_output = generate_text(
                    model,
                    tokenizer,
                    prompt_text,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                generation_error = ""
        except Exception as exc:
            raw_output = ""
            generation_error = str(exc)
        solution, meta = recover_solution(raw_output, task["starter_code"], task["entry_point"])
        meta.update(
            {
                "task_id": task["task_id"],
                "entry_point": task["entry_point"],
                "sample_index": sample_index,
            }
        )
        if generation_error:
            meta["generation_error"] = generation_error
        append_jsonl(output_path, {"task_id": task["task_id"], "solution": solution})
        append_jsonl(meta_path, meta)
        written += 1
        if generation_error:
            error_count += 1
    print(f"Wrote {written} samples to {output_path}")
    print(f"Saved metadata to {meta_path}")
    if error_count:
        raise SystemExit(f"{error_count} generations failed after retries; refusing to run EvalPlus on placeholders.")


if __name__ == "__main__":
    main()
