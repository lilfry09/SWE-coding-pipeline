#!/usr/bin/env python3
"""Executable Python reward for direct-code GRPO.

This is a lightweight local runner, not a security sandbox. Use trusted coding
benchmark tasks and keep timeouts low.
"""

from __future__ import annotations

import argparse
import ast
import json
import multiprocessing as mp
import re
import traceback
from dataclasses import dataclass, asdict
from typing import Any, Iterable, List


FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
CODE_START_RE = re.compile(r"^(?:from\s+\S+\s+import\s+|import\s+|def\s+|class\s+)", re.MULTILINE)
# 这些 pattern 是早期 GRPO 失败分析里观察到的 defensive shortcut。
# penalty 不是 hard ban，而是给 reward 一个轻量行为约束。
DEFENSIVE_RE = re.compile(
    r"\bassert\s+isinstance\s*\("
    r"|\bif\s+not\s+isinstance\s*\("
    r"|\braise\s+(?:ValueError|TypeError|AssertionError)\b"
)
DEFENSIVE_ALLOWED_RE = re.compile(
    r"\b("
    r"raise|exception|invalid|error|typeerror|valueerror|assertionerror|"
    r"validate|validation|bad\s+input|wrong\s+input"
    r")\b",
    re.IGNORECASE,
)
EXPLANATION_RE = re.compile(r"(?im)^\s*(here|explanation|note:|this function|the code)\b")


@dataclass
class ExecutionResult:
    # 这个结构同时记录功能正确性和行为信号。
    # 面试时可以强调：reward 不是只返回一个分数，还保留可诊断的 status。
    task_id: str | None
    reward: float
    status: str
    raw_reward: float = 0.0
    behavior_penalty: float = 0.0
    compile_ok: bool = False
    public_passed: int = 0
    public_total: int = 0
    plus_passed: int = 0
    plus_total: int = 0
    defensive_checks: int = 0
    top_level_asserts: int = 0
    top_level_prints: int = 0
    has_markdown: bool = False
    has_explanation: bool = False
    error: str = ""


def normalize_completion(completion: Any) -> str:
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        if "content" in completion:
            return str(completion["content"])
        if "text" in completion:
            return str(completion["text"])
    if isinstance(completion, list):
        return "\n".join(part for item in completion if (part := normalize_completion(item)))
    return str(completion)


def normalize_tests(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            try:
                loaded = json.loads(stripped)
            except json.JSONDecodeError:
                loaded = None
            if isinstance(loaded, list):
                return normalize_tests(loaded)
        return [line.strip() for line in stripped.splitlines() if line.strip()]
    return [str(value).strip()]


def extract_code(text: str, entry_point: str | None = None, max_code_chars: int = 20000) -> str:
    # 和 EvalPlus 评测保持一致：先处理 markdown fence，再尝试从 def/import/class 开始恢复代码。
    # 这样 reward 看到的是“实际会被执行的代码”，而不是原始自然语言输出。
    stripped = text.strip()
    if not stripped:
        return ""

    fenced = FENCE_RE.findall(stripped)
    if fenced:
        stripped = max((block.strip() for block in fenced), key=len, default="")

    if len(stripped) > max_code_chars:
        stripped = stripped[:max_code_chars]

    try:
        compile(stripped, "<candidate>", "exec")
        return stripped
    except SyntaxError:
        pass

    match = CODE_START_RE.search(stripped)
    if match:
        candidate = stripped[match.start() :].strip()
        if len(candidate) > max_code_chars:
            candidate = candidate[:max_code_chars]
        return candidate

    if entry_point:
        marker = f"def {entry_point}("
        index = stripped.find(marker)
        if index != -1:
            return stripped[index:].strip()[:max_code_chars]

    return stripped


def analyze_completion_behavior(
    completion: Any,
    *,
    entry_point: str | None = None,
    max_code_chars: int = 20000,
) -> dict[str, Any]:
    # 只做轻量静态分析，不判断算法对错。
    # 这些信号用于发现 markdown、顶层 print/assert、defensive checks 等 reward hacking 痕迹。
    raw_text = normalize_completion(completion)
    code = extract_code(raw_text, entry_point=entry_point, max_code_chars=max_code_chars)
    top_level_asserts = 0
    top_level_prints = 0
    compile_ok = False
    try:
        tree = ast.parse(code)
        compile_ok = True
        for node in tree.body:
            if isinstance(node, ast.Assert):
                top_level_asserts += 1
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and getattr(node.value.func, "id", None) == "print"
            ):
                top_level_prints += 1
    except SyntaxError:
        pass
    return {
        "compile_ok": compile_ok,
        "defensive_checks": len(DEFENSIVE_RE.findall(code)),
        "top_level_asserts": top_level_asserts,
        "top_level_prints": top_level_prints,
        "has_markdown": "```" in raw_text,
        "has_explanation": bool(EXPLANATION_RE.search(raw_text)),
    }


def _run_tests_worker(code: str, public_tests: list[str], plus_tests: list[str], queue: mp.Queue) -> None:
    # 在子进程中执行候选代码和测试，主进程可以用 timeout 杀掉卡死样例。
    # 注意：这是轻量 runner，不是安全 sandbox，只适合可信 benchmark。
    namespace: dict[str, Any] = {}
    result = {
        "public_passed": 0,
        "public_total": len(public_tests),
        "plus_passed": 0,
        "plus_total": len(plus_tests),
        "error": "",
    }
    try:
        compiled = compile(code, "<candidate>", "exec")
        exec(compiled, namespace)
        for test in public_tests:
            exec(test, namespace)
            result["public_passed"] += 1
        for test in plus_tests:
            exec(test, namespace)
            result["plus_passed"] += 1
        queue.put(result)
    except BaseException:
        result["error"] = traceback.format_exc(limit=4)
        queue.put(result)


class ExecutableCodeReward:
    """TRL-compatible executable reward for Python code tasks.

    这个类是 direct-code GRPO 的 reward function。TRL 训练时只需要一个
    `list[float]` 作为 reward，但这里额外保存 `last_results`，用于之后
    统计 compile rate、public/plus pass rate、timeout rate 和 defensive
    shortcut rate。也就是说，它既是训练信号，也是 failure analysis 的数据源。
    """

    def __init__(
        self,
        *,
        timeout_seconds: float = 3.0,
        max_code_chars: int = 20000,
        defensive_check_penalty: float = 0.0,
        max_defensive_penalty: float = 0.0,
        gate_defensive_penalty_by_prompt: bool = False,
        top_level_statement_penalty: float = 0.0,
        markdown_penalty: float = 0.0,
        explanation_penalty: float = 0.0,
        verbose: bool = False,
    ):
        # 每个候选代码最多执行多久。这里用较短 timeout，是为了防止
        # 模型生成死循环或极慢算法时拖死整个 GRPO batch。
        self.timeout_seconds = float(timeout_seconds)

        # 最多保留多少字符的模型输出参与执行。这个限制主要防止模型输出
        # 大段解释、重复代码或异常长文本，导致 compile/test 阶段资源失控。
        self.max_code_chars = int(max_code_chars)

        # defensive_check_penalty 用来约束早期 bad case 里观察到的
        # assert isinstance / raise TypeError / raise ValueError 等 shortcut。
        # max_defensive_penalty 则防止一个 completion 因多次命中规则被扣得过狠。
        self.defensive_check_penalty = float(defensive_check_penalty)
        self.max_defensive_penalty = float(max_defensive_penalty)

        # 如果打开 gate，会先看 prompt 是否真的要求 invalid/error/raise。
        # 题目本身要求输入校验时，不应该惩罚 defensive code。
        self.gate_defensive_penalty_by_prompt = bool(gate_defensive_penalty_by_prompt)

        # 这些 penalty 处理的是输出协议问题：EvalPlus/direct-code 期望纯代码，
        # 顶层 assert/print、markdown fence 和解释文字都会污染 verifier。
        self.top_level_statement_penalty = float(top_level_statement_penalty)
        self.markdown_penalty = float(markdown_penalty)
        self.explanation_penalty = float(explanation_penalty)
        self.verbose = bool(verbose)

        # TRL 只消费 reward list；这里额外保留结构化结果，方便训练后
        # 分析 reward 分布和失败类型，而不是只看最终 pass@1。
        self.last_results: list[ExecutionResult] = []

    def _should_penalize_defensive_checks(self, prompt: str | None) -> bool:
        # 如果题目本身要求 invalid/error/raise/validation，就不惩罚 defensive code；
        # 否则才把它视为可能的 shortcut。
        if not self.gate_defensive_penalty_by_prompt:
            return True
        return not bool(prompt and DEFENSIVE_ALLOWED_RE.search(prompt))

    def _apply_behavior_penalty(
        self,
        reward: float,
        raw_text: str,
        code: str,
        entry_point: str | None,
        prompt: str | None,
    ) -> tuple[float, float, dict[str, Any]]:
        # 先算功能 reward，再扣行为 penalty。
        # 这样模型仍然以通过测试为主，但不鼓励用 markdown/解释/顶层断言/无要求 raise 来刷分。
        behavior = analyze_completion_behavior(raw_text, entry_point=entry_point, max_code_chars=self.max_code_chars)
        penalty = 0.0
        if behavior["defensive_checks"] and self._should_penalize_defensive_checks(prompt):
            # defensive penalty 是按命中次数线性累加的，但会被 max_defensive_penalty 截断。
            # 这样能惩罚明显的行为偏移，又不会覆盖 functional reward 的主信号。
            defensive_penalty = self.defensive_check_penalty * int(behavior["defensive_checks"])
            if self.max_defensive_penalty > 0:
                defensive_penalty = min(defensive_penalty, self.max_defensive_penalty)
            penalty += defensive_penalty
        if behavior["top_level_asserts"] or behavior["top_level_prints"]:
            # 顶层 assert/print 常见于 demo code 或 public-test hardcoding。
            # 它们不一定让代码功能错误，但会让输出协议偏离“只交函数实现”。
            penalty += self.top_level_statement_penalty
        if behavior["has_markdown"]:
            # markdown fence 在人工阅读时友好，但会给代码抽取和 verifier 引入不确定性。
            penalty += self.markdown_penalty
        if behavior["has_explanation"]:
            # direct-code 目标是可执行代码；解释文字会降低和 EvalPlus 协议的一致性。
            penalty += self.explanation_penalty
        return max(-1.0, float(reward) - penalty), penalty, behavior

    def _compute_single(
        self,
        completion: Any,
        *,
        prompt: str | None = None,
        task_id: str | None = None,
        entry_point: str | None = None,
        public_tests: Any = None,
        plus_tests: Any = None,
    ) -> ExecutionResult:
        # 面试锚点：单个 completion 的 reward 计算流程。
        # extract code -> compile -> public tests -> plus tests -> behavior penalty -> status/reward。
        # 这里的设计目标是“分层可诊断”，而不是只给 pass/fail 二值分数。
        raw_text = normalize_completion(completion)

        # 模型可能输出 markdown、解释文字，或者先写自然语言再写 def。
        # reward 必须和评测协议看见的代码一致，所以先抽取真正会执行的片段。
        code = extract_code(raw_text, entry_point=entry_point, max_code_chars=self.max_code_chars)
        if not code:
            # 空输出说明模型没有给出可执行候选，是最弱的训练信号。
            return ExecutionResult(task_id=task_id, reward=-1.0, status="empty")

        try:
            # 先在主进程做一次轻量 compile check。语法错误不需要启动子进程跑测试。
            compile(code, "<candidate>", "exec")
        except SyntaxError as exc:
            return ExecutionResult(task_id=task_id, reward=-0.7, status="compile_error", error=str(exc))

        public = normalize_tests(public_tests)
        plus = normalize_tests(plus_tests)
        if not public and not plus:
            # 没有测试时只能确认“可编译”，不能证明语义正确，所以只给小正分。
            return ExecutionResult(task_id=task_id, reward=0.1, status="compile_only", compile_ok=True)

        # 候选代码和 tests 在子进程里执行。这样主进程可以在 timeout 后 terminate，
        # 避免死循环、阻塞 I/O 或异常代码拖垮整个训练进程。
        queue: mp.Queue = mp.Queue()
        process = mp.Process(target=_run_tests_worker, args=(code, public, plus, queue))
        process.start()
        process.join(self.timeout_seconds)
        if process.is_alive():
            process.terminate()
            process.join(0.5)
            return ExecutionResult(
                task_id=task_id,
                reward=-0.3,
                status="timeout",
                compile_ok=True,
                public_total=len(public),
                plus_total=len(plus),
                error=f"Timed out after {self.timeout_seconds:.2f}s",
            )

        # worker 会把 public/plus 通过数量和错误栈写回 queue。
        # 如果 queue 为空，说明 worker 非正常退出，也按 runtime error 处理。
        payload = queue.get() if not queue.empty() else {"error": "worker produced no result"}
        public_passed = int(payload.get("public_passed", 0))
        public_total = int(payload.get("public_total", len(public)))
        plus_passed = int(payload.get("plus_passed", 0))
        plus_total = int(payload.get("plus_total", len(plus)))
        error = str(payload.get("error") or "")

        if error and public_passed == 0 and plus_passed == 0:
            # 代码可编译但一运行就挂，给 runtime_error。这里仍然会套 behavior penalty，
            # 因为即使功能失败，也可能暴露 markdown/defensive shortcut 等行为偏移。
            reward, penalty, behavior = self._apply_behavior_penalty(-0.3, raw_text, code, entry_point, prompt)
            return ExecutionResult(
                task_id=task_id,
                reward=reward,
                status="runtime_error",
                raw_reward=-0.3,
                behavior_penalty=penalty,
                compile_ok=True,
                public_passed=public_passed,
                public_total=public_total,
                plus_passed=plus_passed,
                plus_total=plus_total,
                defensive_checks=int(behavior["defensive_checks"]),
                top_level_asserts=int(behavior["top_level_asserts"]),
                top_level_prints=int(behavior["top_level_prints"]),
                has_markdown=bool(behavior["has_markdown"]),
                has_explanation=bool(behavior["has_explanation"]),
                error=error,
            )

        # reward 分层设计：
        # - 0.1：能编译/能启动；
        # - 0.1~0.7：public tests 通过比例；
        # - 0.7~1.0：plus tests 通过比例；
        # - 1.0：public 和 plus 全过。
        # 这样 GRPO 在早期也能从 partial pass 中获得连续信号。
        reward = 0.1
        status = "compile_ok"
        if public_total:
            # public tests 给基础功能信号；通过 public 但没过 plus，说明可能只学到粗粒度正确性。
            public_rate = public_passed / public_total
            reward = max(reward, 0.1 + 0.6 * public_rate)
            status = "public_partial"
            if public_passed == public_total:
                reward = max(reward, 0.7)
                status = "public_pass"
        if plus_total and (not public_total or public_passed == public_total):
            # plus tests 是更接近 hidden evaluation 的信号，最终全过才给 1.0。
            # 只有 public 全过后才看 plus，避免“public 都没掌握却靠少数 plus 碰巧得分”。
            plus_rate = plus_passed / plus_total
            reward = max(reward, 0.7 + 0.3 * plus_rate)
            status = "plus_partial"
            if plus_passed == plus_total:
                reward = 1.0
                status = "plus_pass"

        raw_reward = float(reward)

        # raw_reward 是纯功能分；reward 是扣过行为 penalty 后的训练分。
        # 同时保留两者，可以区分“功能没学会”和“功能对但输出协议/行为有问题”。
        reward, penalty, behavior = self._apply_behavior_penalty(raw_reward, raw_text, code, entry_point, prompt)
        return ExecutionResult(
            task_id=task_id,
            reward=float(reward),
            status=status,
            raw_reward=raw_reward,
            behavior_penalty=penalty,
            compile_ok=True,
            public_passed=public_passed,
            public_total=public_total,
            plus_passed=plus_passed,
            plus_total=plus_total,
            defensive_checks=int(behavior["defensive_checks"]),
            top_level_asserts=int(behavior["top_level_asserts"]),
            top_level_prints=int(behavior["top_level_prints"]),
            has_markdown=bool(behavior["has_markdown"]),
            has_explanation=bool(behavior["has_explanation"]),
            error=error,
        )

    def score_batch(
        self,
        prompts: List[str] | None = None,
        completions: List[Any] | None = None,
        responses: List[Any] | None = None,
        *,
        task_id: Iterable[Any] | None = None,
        entry_point: Iterable[Any] | None = None,
        public_tests: Iterable[Any] | None = None,
        plus_tests: Iterable[Any] | None = None,
        **_: Any,
    ) -> list[float]:
        # TRL/GRPO 调用的 batch 接口。last_results 会保留每个样本的详细诊断信息，
        # 后续可以统计 compile rate、public/plus pass、defensive rate。
        # TRL 不同版本可能把模型输出叫 completions 或 responses，这里做兼容。
        outputs = completions if completions is not None else responses
        if outputs is None:
            return []

        count = len(outputs)

        def expand(values: Iterable[Any] | None, default: Any = None) -> list[Any]:
            # reward function 会收到一批 completion，但 task_id/entry_point/tests
            # 可能来自 dataset columns。这里把每个字段扩展到 batch 等长，
            # 避免某些字段缺失时索引越界。
            if values is None:
                return [default] * count
            expanded = list(values)
            if len(expanded) < count:
                expanded.extend([default] * (count - len(expanded)))
            return expanded

        task_ids = expand(task_id)
        entry_points = expand(entry_point)
        prompt_values = expand(prompts)
        public_values = expand(public_tests, [])
        plus_values = expand(plus_tests, [])

        # 对 batch 中每个 completion 独立打分。这里没有共享 namespace，
        # 避免一个候选代码污染另一个候选代码的执行环境。
        self.last_results = [
            self._compute_single(
                output,
                prompt=None if prompt_values[index] is None else str(prompt_values[index]),
                task_id=None if task_ids[index] is None else str(task_ids[index]),
                entry_point=None if entry_points[index] is None else str(entry_points[index]),
                public_tests=public_values[index],
                plus_tests=plus_values[index],
            )
            for index, output in enumerate(outputs)
        ]
        if self.verbose and self.last_results:
            # 训练时可选打印 batch 级摘要。这个日志比单看 loss 更有用，
            # 因为它能直接暴露 reward 是否退化成全 compile_error / 全 plus_pass。
            statuses: dict[str, int] = {}
            for result in self.last_results:
                statuses[result.status] = statuses.get(result.status, 0) + 1
            print(
                "ExecutableCodeReward "
                + json.dumps(
                    {
                        "mean_reward": sum(item.reward for item in self.last_results) / len(self.last_results),
                        "statuses": statuses,
                    },
                    sort_keys=True,
                )
            )
        return [result.reward for result in self.last_results]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score completions with executable Python tests")
    parser.add_argument("--jsonl", required=True, help="Rows with completion/public_tests/plus_tests")
    parser.add_argument("--timeout-seconds", type=float, default=3.0)
    args = parser.parse_args()

    reward = ExecutableCodeReward(timeout_seconds=args.timeout_seconds, verbose=True)
    rows = []
    with open(args.jsonl, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    scores = reward.score_batch(
        completions=[row.get("completion") or row.get("response") for row in rows],
        task_id=[row.get("task_id") for row in rows],
        entry_point=[row.get("entry_point") for row in rows],
        public_tests=[row.get("public_tests") for row in rows],
        plus_tests=[row.get("plus_tests") for row in rows],
    )
    for row, score, result in zip(rows, scores, reward.last_results):
        print(json.dumps({"task_id": row.get("task_id"), "score": score, **asdict(result)}, ensure_ascii=False))


if __name__ == "__main__":
    mp.set_start_method("fork", force=True)
    main()
