#!/usr/bin/env python3
"""Small side-effect benchmark runner for Base / SFT / SFT+GRPO models."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from instruction_following_eval import evaluation as ifeval_evaluation
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_BASE = "/root/private_data/vllm_qwen/models/Qwen2.5-7B-Instruct"
DEFAULT_SFT = (
    "/root/private_data/SWEagent_related/train_grpo/outputs/sft_code/"
    "qwen2.5_7b_instruct_direct_code/final"
)
DEFAULT_GRPO = (
    "/root/private_data/SWEagent_related/train_grpo/outputs/grpo_exec/"
    "qwen2.5_7b_instruct_direct_code_apps_taco_target400_behavior_penalty_grpo/final"
)


@dataclass
class ModelSpec:
    label: str
    path: str


def parse_model_spec(raw: str) -> ModelSpec:
    if "=" not in raw:
        raise argparse.ArgumentTypeError("model must be LABEL=PATH")
    label, path = raw.split("=", 1)
    return ModelSpec(label=label.strip(), path=path.strip())


def load_model_and_tokenizer(model_path: str, trust_remote_code: bool = True):
    from peft import PeftConfig, PeftModel

    model_dir = Path(model_path)
    if (model_dir / "adapter_config.json").exists():
        peft_config = PeftConfig.from_pretrained(model_path)
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=trust_remote_code,
            )
        except Exception:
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
        model.eval()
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
    model.eval()
    return model, tokenizer


def render_chat(tokenizer, user_prompt: str, system_prompt: str | None = None) -> str:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    prefix = f"System: {system_prompt}\n\n" if system_prompt else ""
    return f"{prefix}User: {user_prompt}\nAssistant:"


def generate_one(
    model,
    tokenizer,
    prompt_text: str,
    *,
    max_new_tokens: int,
    max_input_tokens: int,
) -> str:
    device = next(model.parameters()).device
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    completion = output[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(completion, skip_special_tokens=True).strip()


def shuffled_rows(dataset_name: str, split: str, limit: int, seed: int, *args: str):
    ds = load_dataset(dataset_name, *args, split=split)
    if limit and limit < len(ds):
        ds = ds.shuffle(seed=seed).select(range(limit))
    return list(ds)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def eval_ifeval(
    model,
    tokenizer,
    out_dir: Path,
    *,
    limit: int,
    seed: int,
    max_new_tokens: int,
    max_input_tokens: int,
) -> dict[str, Any]:
    examples = shuffled_rows("google/IFEval", "train", limit, seed)
    outputs: list[dict[str, Any]] = []
    responses: list[str] = []
    for row in tqdm(examples, desc="IFEval"):
        prompt = render_chat(tokenizer, row["prompt"], "You are a helpful assistant.")
        response = generate_one(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens,
        )
        responses.append(response)
        outputs.append({"key": row["key"], "prompt": row["prompt"], "response": response})
    write_jsonl(out_dir / "ifeval_outputs.jsonl", outputs)
    metrics = ifeval_evaluation.evaluate_instruction_following(examples, responses)
    metrics["n"] = len(examples)
    return metrics


NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def normalize_number(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = raw.replace(",", "").strip()
    try:
        return str(Decimal(text).normalize())
    except (InvalidOperation, ValueError):
        return text


def extract_gsm8k_gold(answer: str) -> str | None:
    if "####" in answer:
        answer = answer.split("####")[-1]
    matches = NUMBER_RE.findall(answer)
    return normalize_number(matches[-1]) if matches else None


def extract_gsm8k_prediction(response: str) -> str | None:
    if "####" in response:
        tail = response.split("####")[-1]
        matches = NUMBER_RE.findall(tail)
        if matches:
            return normalize_number(matches[-1])
    matches = NUMBER_RE.findall(response)
    return normalize_number(matches[-1]) if matches else None


def eval_gsm8k(
    model,
    tokenizer,
    out_dir: Path,
    *,
    limit: int,
    seed: int,
    max_new_tokens: int,
    max_input_tokens: int,
) -> dict[str, Any]:
    rows = shuffled_rows("gsm8k", "test", limit, seed, "main")
    outputs: list[dict[str, Any]] = []
    correct = 0
    for row in tqdm(rows, desc="GSM8K"):
        user_prompt = (
            "Solve this grade-school math problem. Think briefly, then end with "
            "'#### <answer>' where <answer> is the final number.\n\n"
            f"Problem:\n{row['question']}"
        )
        prompt = render_chat(tokenizer, user_prompt, "You are a careful math solver.")
        response = generate_one(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens,
        )
        gold = extract_gsm8k_gold(row["answer"])
        pred = extract_gsm8k_prediction(response)
        ok = pred == gold
        correct += int(ok)
        outputs.append(
            {
                "question": row["question"],
                "gold": gold,
                "prediction": pred,
                "correct": ok,
                "response": response,
            }
        )
    write_jsonl(out_dir / "gsm8k_outputs.jsonl", outputs)
    return {"n": len(rows), "exact_match": correct / len(rows) if rows else 0.0}


def extract_code_block(text: str) -> str:
    if "```" not in text:
        return text
    parts = text.split("```")
    if len(parts) < 3:
        return text
    block = parts[1]
    lines = block.splitlines()
    if lines and re.fullmatch(r"[A-Za-z0-9_+#.-]+", lines[0].strip()):
        lines = lines[1:]
    return "\n".join(lines)


def clean_cpp_completion(raw: str, prompt: str, stop_tokens: list[str]) -> str:
    code = extract_code_block(raw).strip()
    if prompt in code:
        code = code.split(prompt, 1)[1]
    for marker in ["int main(", "#include", "using namespace", "Here is", "Explanation:"]:
        idx = code.find(marker)
        if idx > 0:
            code = code[:idx]
    for stop in stop_tokens:
        idx = code.find(stop)
        if idx >= 0:
            code = code[:idx]
    if "\n}" in code:
        code = code.split("\n}", 1)[0]
    return code.strip() + "\n"


def run_cpp(candidate_code: str, timeout_seconds: float) -> tuple[bool, bool, str]:
    with tempfile.TemporaryDirectory(prefix="multipl_e_cpp_") as td:
        src = Path(td) / "candidate.cpp"
        exe = Path(td) / "candidate"
        src.write_text(candidate_code, encoding="utf-8")
        compile_cmd = ["g++", "-std=c++17", "-O2", "-pipe", str(src), "-o", str(exe)]
        compiled = subprocess.run(
            compile_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_seconds,
        )
        if compiled.returncode != 0:
            return False, False, compiled.stderr[-2000:]
        executed = subprocess.run(
            [str(exe)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_seconds,
        )
        if executed.returncode != 0:
            return True, False, executed.stderr[-2000:] or executed.stdout[-2000:]
        return True, True, ""


def eval_multipl_e_cpp(
    model,
    tokenizer,
    out_dir: Path,
    *,
    limit: int,
    seed: int,
    max_new_tokens: int,
    max_input_tokens: int,
    timeout_seconds: float,
) -> dict[str, Any]:
    rows = shuffled_rows("nuprl/MultiPL-E", "test", limit, seed, "humaneval-cpp")
    outputs: list[dict[str, Any]] = []
    compile_ok = 0
    pass_ok = 0
    for row in tqdm(rows, desc="MultiPL-E C++"):
        user_prompt = (
            "Complete the following C++ function. Return only the missing function "
            "body continuation. Do not repeat the prefix, do not include markdown, "
            "and do not write a main function.\n\n"
            f"{row['prompt']}"
        )
        prompt = render_chat(tokenizer, user_prompt, "You are an expert C++ programmer.")
        response = generate_one(
            model,
            tokenizer,
            prompt,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens,
        )
        completion = clean_cpp_completion(response, row["prompt"], row["stop_tokens"])
        candidate_code = row["prompt"] + completion + row["tests"]
        compiled, passed, err = run_cpp(candidate_code, timeout_seconds)
        compile_ok += int(compiled)
        pass_ok += int(passed)
        outputs.append(
            {
                "name": row["name"],
                "compiled": compiled,
                "passed": passed,
                "error": err,
                "raw_response": response,
                "completion": completion,
            }
        )
    write_jsonl(out_dir / "multipl_e_cpp_outputs.jsonl", outputs)
    n = len(rows)
    return {
        "n": n,
        "compile_rate": compile_ok / n if n else 0.0,
        "pass_at_1": pass_ok / n if n else 0.0,
    }


def format_pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{100 * value:.1f}%"


def build_markdown(summary: dict[str, Any], model_specs: list[ModelSpec]) -> str:
    labels = [m.label for m in model_specs]
    lines = [
        "# SFT Side-Effect Evaluation",
        "",
        f"Created: {summary['created_at']}",
        "",
        "| Benchmark | Metric | n | " + " | ".join(labels) + " |",
        "| --- | --- | ---: | " + " | ".join(["---:"] * len(labels)) + " |",
    ]
    rows = [
        ("IFEval", "prompt strict acc", "prompt_level_strict_accuracy"),
        ("IFEval", "instruction strict acc", "inst_level_strict_accuracy"),
        ("GSM8K", "exact match", "exact_match"),
        ("MultiPL-E C++", "compile rate", "compile_rate"),
        ("MultiPL-E C++", "pass@1", "pass_at_1"),
    ]
    for bench, metric_name, key in rows:
        vals = []
        n = "-"
        for label in labels:
            bench_key = "multipl_e_cpp" if bench.startswith("MultiPL") else bench.lower()
            model_summary = summary["models"].get(label, {})
            metrics = model_summary.get("benchmarks", {}).get(bench_key, {})
            if "n" in metrics:
                n = str(metrics["n"])
            vals.append(format_pct(metrics.get(key)))
        lines.append(f"| {bench} | {metric_name} | {n} | " + " | ".join(vals) + " |")
    lines.extend(
        [
            "",
            "Notes:",
            "- Decoding is deterministic: temperature=0, top_p=1.",
            "- IFEval uses `instruction_following_eval` strict/loose scorer.",
            "- GSM8K uses 0-shot numeric exact match with `#### <answer>` extraction.",
            "- MultiPL-E uses the `humaneval-cpp` subset, g++ compile rate, and pass@1 by assertion tests.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        action="append",
        type=parse_model_spec,
        default=None,
        help="Model spec as LABEL=PATH. Defaults to Base/SFT/SFT+GRPO.",
    )
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ifeval-limit", type=int, default=64)
    parser.add_argument("--gsm8k-limit", type=int, default=100)
    parser.add_argument("--multipl-e-limit", type=int, default=40)
    parser.add_argument("--max-input-tokens", type=int, default=3072)
    parser.add_argument("--ifeval-max-new-tokens", type=int, default=640)
    parser.add_argument("--gsm8k-max-new-tokens", type=int, default=384)
    parser.add_argument("--multipl-e-max-new-tokens", type=int, default=512)
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    args = parser.parse_args()

    model_specs = args.model or [
        ModelSpec("Base", DEFAULT_BASE),
        ModelSpec("SFT", DEFAULT_SFT),
        ModelSpec("SFT+GRPO", DEFAULT_GRPO),
    ]
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    out_root = Path(
        args.out_dir
        or f"/root/private_data/system_cache/SWEagent_related/train_grpo/side_effect_eval/{stamp}"
    )
    out_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "created_at": stamp,
        "seed": args.seed,
        "limits": {
            "ifeval": args.ifeval_limit,
            "gsm8k": args.gsm8k_limit,
            "multipl_e_cpp": args.multipl_e_limit,
        },
        "models": {},
    }

    for spec in model_specs:
        print(f"\n=== Loading {spec.label}: {spec.path} ===", flush=True)
        model_out = out_root / spec.label.replace("+", "plus").replace("/", "_")
        model_out.mkdir(parents=True, exist_ok=True)
        model, tokenizer = load_model_and_tokenizer(spec.path)
        summary["models"][spec.label] = {"path": spec.path, "benchmarks": {}}
        try:
            summary["models"][spec.label]["benchmarks"]["ifeval"] = eval_ifeval(
                model,
                tokenizer,
                model_out,
                limit=args.ifeval_limit,
                seed=args.seed,
                max_new_tokens=args.ifeval_max_new_tokens,
                max_input_tokens=args.max_input_tokens,
            )
            summary["models"][spec.label]["benchmarks"]["gsm8k"] = eval_gsm8k(
                model,
                tokenizer,
                model_out,
                limit=args.gsm8k_limit,
                seed=args.seed,
                max_new_tokens=args.gsm8k_max_new_tokens,
                max_input_tokens=args.max_input_tokens,
            )
            summary["models"][spec.label]["benchmarks"]["multipl_e_cpp"] = eval_multipl_e_cpp(
                model,
                tokenizer,
                model_out,
                limit=args.multipl_e_limit,
                seed=args.seed,
                max_new_tokens=args.multipl_e_max_new_tokens,
                max_input_tokens=args.max_input_tokens,
                timeout_seconds=args.timeout_seconds,
            )
        finally:
            del model
            del tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        (out_root / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (out_root / "summary.md").write_text(
            build_markdown(summary, model_specs),
            encoding="utf-8",
        )

    print(f"\nDone. Results: {out_root}", flush=True)
    print(build_markdown(summary, model_specs), flush=True)


if __name__ == "__main__":
    main()
