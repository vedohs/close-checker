"""Inspect AI task, solver, custom scorers/metrics, and offline mock evaluation runner for close-checker."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from inspect_ai import Task, eval as inspect_eval, task
from inspect_ai.log import EvalLog
from inspect_ai.model import ChatMessage, ChatMessageSystem, ModelOutput, ModelUsage
from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, Target, mean, metric, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from close_checker.money import dollars
from close_checker_eval.dataset import CaseLoader, SYSTEM_PROMPT, build_dataset, default_case_loader
from close_checker_eval.replay import replay_month_submission, verdict_to_plain


@metric
def finding_resolution_metric() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        hits = sum(score.score.metadata["verdict"]["resolved_open_count"] for score in scores)
        total = sum(score.score.metadata["verdict"]["expected_open_count"] for score in scores)
        return hits / total if total > 0 else 0.0

    return compute


@metric
def error_resolution_metric() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        hits = sum(score.score.metadata["verdict"]["resolved_error_count"] for score in scores)
        total = sum(score.score.metadata["verdict"]["expected_error_count"] for score in scores)
        return hits / total if total > 0 else 0.0

    return compute


@metric
def accepted_cause_metric() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        hits = sum(score.score.metadata["verdict"]["accepted_cause_hits"] for score in scores)
        total = sum(score.score.metadata["verdict"]["accepted_cause_total"] for score in scores)
        return hits / total if total > 0 else 0.0

    return compute


@metric
def unseen_error_detection_metric() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        hits = sum(score.score.metadata["verdict"]["resolved_unseen_count"] for score in scores)
        total = sum(score.score.metadata["verdict"]["expected_unseen_count"] for score in scores)
        return hits / total if total > 0 else 0.0

    return compute


@metric
def clean_month_false_alarm_metric() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        clean_scores = [
            score for score in scores if score.score.metadata["verdict"]["expected_error_count"] == 0
        ]
        if not clean_scores:
            return 0.0
        alarms = sum(1 for score in clean_scores if score.score.metadata["verdict"]["clean_month_false_alarm"])
        return alarms / len(clean_scores)

    return compute


@solver
def close_checker_solver(system_prompt: str = SYSTEM_PROMPT) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        has_system = any(isinstance(message, ChatMessageSystem) for message in state.messages)
        if not has_system:
            state.messages.insert(0, ChatMessageSystem(content=system_prompt))
        return await generate(state)

    return solve


@scorer(
    metrics=[
        {
            "exact_close": [mean()],
            "double_entry_balanced": [mean()],
            "zero_new_regressions": [mean()],
            "residual_distance_cents": [mean()],
            "false_positive_clean_lines": [mean()],
        },
        finding_resolution_metric(),
        error_resolution_metric(),
        accepted_cause_metric(),
        unseen_error_detection_metric(),
        clean_month_false_alarm_metric(),
    ]
)
def close_checker_scorer(case_loader: CaseLoader | None = None) -> Scorer:
    loader = case_loader or default_case_loader()

    async def score(state: TaskState, target: Target) -> Score:
        seed = int(state.metadata["seed"])
        month = int(state.metadata["month"])
        fixture = loader(seed)
        completion = state.output.completion if state.output and state.output.completion is not None else ""
        verdict = replay_month_submission(fixture, month, completion)
        explanation = (
            f"seed {seed} month {month:02d}: exact_close={verdict.exact_close}, "
            f"residual=${dollars(verdict.residual_distance_cents)}, "
            f"resolved={verdict.resolved_error_count}/{verdict.expected_error_count}, "
            f"unseen={verdict.resolved_unseen_count}/{verdict.expected_unseen_count}, "
            f"regressions={verdict.new_regression_count}, "
            f"fp_lines={verdict.false_positive_clean_lines}"
        )
        return Score(
            value={
                "exact_close": 1.0 if verdict.exact_close else 0.0,
                "double_entry_balanced": 1.0 if verdict.double_entry_balanced else 0.0,
                "zero_new_regressions": 1.0 if verdict.zero_new_regressions else 0.0,
                "residual_distance_cents": float(verdict.residual_distance_cents),
                "false_positive_clean_lines": float(verdict.false_positive_clean_lines),
            },
            answer=completion,
            explanation=explanation,
            metadata={"verdict": verdict_to_plain(verdict)},
        )

    return score


@task
def close_checker_task(
    split: str = "dev",
    seeds: Sequence[int] | None = None,
    months: Sequence[int] | None = None,
    case_loader: CaseLoader | None = None,
    system_prompt: str = SYSTEM_PROMPT,
    name: str | None = None,
) -> Task:
    dataset = build_dataset(split=split, seeds=seeds, months=months, case_loader=case_loader)
    return Task(
        dataset=dataset,
        solver=close_checker_solver(system_prompt=system_prompt),
        scorer=close_checker_scorer(case_loader=case_loader),
        name=name or f"close_checker_{split}",
    )


def build_mock_model_output(
    content: str,
    *,
    model: str = "mockllm/model",
    input_chars: int = 0,
) -> ModelOutput:
    output = ModelOutput.from_content(model=model, content=content)
    input_tokens = max(1, input_chars // 4)
    output_tokens = max(1, len(content) // 4)
    output.usage = ModelUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )
    return output


def make_mock_responder(
    responses_by_input: Mapping[str, str],
    *,
    model: str = "mockllm/model",
) -> Callable:
    def respond(messages: list[ChatMessage], tools, tool_choice, config) -> ModelOutput:
        user_text = messages[-1].text if hasattr(messages[-1], "text") else str(messages[-1].content)
        if user_text not in responses_by_input:
            raise KeyError("mock responder received an unexpected sample input payload")
        total_input_chars = sum(
            len(message.text if hasattr(message, "text") else str(message.content)) for message in messages
        )
        return build_mock_model_output(responses_by_input[user_text], model=model, input_chars=total_input_chars)

    return respond


def ensure_writable_trace_file(log_dir: Path | str | None = None) -> Path:
    existing = os.environ.get("INSPECT_TRACE_FILE")
    if existing:
        return Path(existing)
    base = Path(log_dir) if log_dir else Path(tempfile.gettempdir()) / "close-checker-inspect"
    base.mkdir(parents=True, exist_ok=True)
    trace_path = base / f"inspect-trace-{os.getpid()}.log"
    os.environ["INSPECT_TRACE_FILE"] = str(trace_path)
    return trace_path


def run_mock_eval(
    task_obj: Task,
    responses_by_input: Mapping[str, str],
    *,
    log_dir: Path | str,
    max_samples: int = 1,
) -> EvalLog:
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    ensure_writable_trace_file(log_path)
    logs = inspect_eval(
        task_obj,
        model="mockllm/model",
        model_args={"custom_outputs": make_mock_responder(responses_by_input)},
        log_dir=str(log_path),
        log_realtime=False,
        display="none",
        max_samples=max_samples,
    )
    if not logs or logs[0].status != "success":
        error_detail = logs[0].error.message if logs and logs[0].error else "unknown error"
        raise RuntimeError(f"Inspect AI evaluation failed: {error_detail}")
    return logs[0]
