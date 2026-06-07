#!/usr/bin/env python3
"""Filter executable reward tasks by strict-SFT sampled pass rate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from code_exec_reward import ExecutableCodeReward
from direct_code_evalplus import load_model_and_tokenizer
from simple_training_utils import build_messages, load_config, read_jsonl, render_messages, split_train_val, write_jsonl


def generate_completions(
    *,
    model,
    tokenizer,
    rendered_prompt: str,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[str]:
    # 用当前 strict SFT policy 对同一道 reward task 采样多次。
    # 这里的采样结果不是最终评测，而是用来估计这道题的“难度”和组内方差。
    device = next(model.parameters()).device
    encoded = tokenizer(rendered_prompt, return_tensors="pt", add_special_tokens=False)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        output_ids = model.generate(
            **encoded,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            num_return_sequences=num_samples,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prompt_len = encoded["input_ids"].shape[1]
    return [
        tokenizer.decode(ids[prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        for ids in output_ids
    ]


def score_task(
    *,
    reward: ExecutableCodeReward,
    record: dict[str, Any],
    completions: list[str],
) -> dict[str, Any]:
    # 对同一道题的多个 completion 跑 executable reward。
    # plus_pass_rate 位于 0.2~0.8 的题最适合 GRPO：既不是全错，也不是全对。
    # 这里的目标不是评测模型最终能力，而是估计这道 reward task 对当前 policy
    # 有没有“区分度”：同一个 prompt 下，completion 之间必须有 reward 差异，
    # GRPO 的 group advantage 才有有效训练信号。
    # 因此 target400 不是从 APPS/TACO 随机抽出的 400 条，而是 strict SFT
    # policy 多采样后处在能力边界附近的题：有的 completion 能过 plus，
    # 有的过不了，正好给 GRPO 提供 group-wise preference signal。
    scores = reward.score_batch(
        completions=completions,

        # score_batch 是 batch 接口，所以把同一道题的 metadata 复制到每个 completion。
        # 这样每个候选都用同一个 entry_point 和同一组 public/plus tests 评分。
        task_id=[record.get("task_id")] * len(completions),
        entry_point=[record.get("entry_point")] * len(completions),
        public_tests=[record.get("public_tests", [])] * len(completions),
        plus_tests=[record.get("plus_tests", [])] * len(completions),
    )

    # ExecutableCodeReward 会把每个 completion 的详细 ExecutionResult 放到 last_results。
    # 这里不用只看 scores，而是读 status，方便区分 compile_error、public_pass、
    # plus_partial、plus_pass 等不同失败/成功层级。
    statuses = [result.status for result in reward.last_results]

    # plus_pass 是最严格的信号：public 和 plus tests 都全过，近似 hidden correctness。
    # 用 plus_pass_rate 做主过滤，可以减少只 overfit public tests 的样本被保留下来。
    plus_passes = sum(1 for status in statuses if status == "plus_pass")

    # public_or_plus_pass_rate 是一个更宽松的辅助统计：
    # 它能反映“至少 public 已经能过”的比例，便于分析一题是完全不可解，
    # 还是已经有粗粒度正确性但 plus 边界条件不稳定。
    public_or_plus_passes = sum(1 for status in statuses if status in {"public_pass", "plus_partial", "plus_pass"})
    return {
        "task_id": record.get("task_id"),
        "entry_point": record.get("entry_point"),
        "source": record.get("source"),
        "difficulty": record.get("difficulty"),
        "num_samples": len(completions),

        # 主过滤指标：保留中等 plus_pass_rate 的题。
        # - 0.0 附近：当前 policy 基本全错，group 内 reward 全低，advantage 弱；
        # - 1.0 附近：当前 policy 基本全对，group 内 reward 全高，advantage 也弱；
        # - 中间区间：同题候选有好有坏，最适合相对优化。
        "plus_pass_rate": plus_passes / len(completions) if completions else 0.0,
        "public_or_plus_pass_rate": public_or_plus_passes / len(completions) if completions else 0.0,

        # mean_reward 和原始 status/scores 都写入 report。
        # 后面可以用它们画 reward distribution，检查数据是否太难、太简单，
        # 或者是否退化成大面积 compile_error/runtime_error。
        "mean_reward": sum(scores) / len(scores) if scores else 0.0,
        "statuses": statuses,
        "scores": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter reward data by sampled pass rate")
    parser.add_argument("--config", default="config_code_sft_grpo.yaml")
    parser.add_argument("--model", default="./outputs/sft_code/qwen2.5_7b_instruct_direct_code/final")
    parser.add_argument("--input", default="./datasets/code_exec_external_apps_taco_raw.jsonl")
    parser.add_argument("--raw-output", default="./datasets/code_exec_external_apps_taco_passrate_raw.jsonl")
    parser.add_argument("--train-output", default="./datasets/code_exec_external_apps_taco_passrate_train.jsonl")
    parser.add_argument("--val-output", default="./datasets/code_exec_external_apps_taco_passrate_val.jsonl")
    parser.add_argument("--report-output", default="./datasets/code_exec_external_apps_taco_passrate_report.jsonl")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--min-pass-rate", type=float, default=0.2)
    parser.add_argument("--max-pass-rate", type=float, default=0.8)
    parser.add_argument("--max-kept", type=int, default=None)
    parser.add_argument("--stop-after-max-kept", action="store_true")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-seconds", type=float, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    model_cfg = config.get("model", {})
    reward_cfg = config.get("reward", {})
    system_prompt = str(model_cfg.get("system_prompt", "")).strip()
    trust_remote_code = bool(model_cfg.get("trust_remote_code", True))

    model, tokenizer = load_model_and_tokenizer(args.model, trust_remote_code)
    model.eval()

    records = read_jsonl(args.input)
    if args.limit:
        records = records[: args.limit]

    reward = ExecutableCodeReward(
        timeout_seconds=float(args.timeout_seconds or reward_cfg.get("timeout_seconds", 3.0)),
        max_code_chars=int(reward_cfg.get("max_code_chars", 20000)),
        verbose=False,
    )

    kept: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        # 先把 prompt 走同一套 chat template，再采样 num_samples 个答案；
        # 然后用 plus_pass_rate 做 pass-rate filtering。
        rendered_prompt = render_messages(
            tokenizer,
            build_messages(system_prompt, str(record.get("prompt", ""))),
            add_generation_prompt=True,
        )
        completions = generate_completions(
            model=model,
            tokenizer=tokenizer,
            rendered_prompt=rendered_prompt,
            num_samples=args.num_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        report = score_task(reward=reward, record=record, completions=completions)
        reports.append(report)
        pass_rate = float(report["plus_pass_rate"])
        if args.min_pass_rate <= pass_rate <= args.max_pass_rate:
            # 保存 pass-rate 统计到 metadata，后面可以做数据分布表和训练诊断。
            updated = dict(record)
            metadata = dict(updated.get("metadata") or {})
            metadata["passrate_filter"] = {
                "plus_pass_rate": pass_rate,
                "public_or_plus_pass_rate": report["public_or_plus_pass_rate"],
                "mean_reward": report["mean_reward"],
                "num_samples": args.num_samples,
            }
            updated["metadata"] = metadata
            kept.append(updated)
        print(
            f"[{index}/{len(records)}] {record.get('task_id')} "
            f"plus_pass_rate={pass_rate:.3f} mean_reward={report['mean_reward']:.3f} kept={len(kept)}",
            flush=True,
        )
        if args.max_kept and len(kept) >= args.max_kept:
            kept = kept[: args.max_kept]
            if args.stop_after_max_kept:
                print(f"Reached max_kept={args.max_kept}; stopping early.", flush=True)
                break

    train_records, val_records = split_train_val(kept, seed=args.seed, val_ratio=args.val_ratio)
    write_jsonl(args.raw_output, kept)
    write_jsonl(args.train_output, train_records)
    write_jsonl(args.val_output, val_records)
    write_jsonl(args.report_output, reports)

    print("Filtered reward data by pass rate")
    print(f"  input: {Path(args.input).resolve()} ({len(records)} samples)")
    print(f"  kept: {len(kept)}")
    print(f"  pass_rate_range: [{args.min_pass_rate}, {args.max_pass_rate}]")
    if args.max_kept:
        print(f"  max_kept: {args.max_kept}")
    print(f"  raw_output: {Path(args.raw_output).resolve()} ({len(kept)} samples)")
    print(f"  train_output: {Path(args.train_output).resolve()} ({len(train_records)} samples)")
    print(f"  val_output: {Path(args.val_output).resolve()} ({len(val_records)} samples)")
    print(f"  report_output: {Path(args.report_output).resolve()} ({len(reports)} samples)")


if __name__ == "__main__":
    main()
