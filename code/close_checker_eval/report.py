"""Exact aggregate metrics, Wilson and seed-clustered bootstrap 95% confidence intervals, and Inspect .eval log summarization."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from inspect_ai.log import EvalLog, read_eval_log

from close_checker.money import dollars
from close_checker_eval.replay import ReplayVerdict, verdict_from_plain

Z_95 = 1.959963984540054


@dataclass(frozen=True)
class ConfidenceInterval:
    point: float
    lower: float
    upper: float
    n: int
    method: str


@dataclass(frozen=True)
class ErrorKindStats:
    label: str
    rules_outcome: str
    total: int
    detected: int
    resolved: int
    fully_correct: int
    resolution_ci: ConfidenceInterval | None


@dataclass(frozen=True)
class AggregateMetrics:
    seed_count: int
    month_count: int
    clean_month_count: int
    error_month_count: int
    total_expected_errors: int
    total_expected_open: int
    total_expected_unseen: int
    exact_close_months: int
    exact_close_rate: ConfidenceInterval | None
    seed_exact_close_bootstrap: ConfidenceInterval | None
    exact_close_error_months: int
    error_month_exact_close_rate: ConfidenceInterval | None
    clean_month_exact_pass_count: int
    clean_month_false_alarm_count: int
    clean_month_false_alarm_rate: ConfidenceInterval | None
    double_entry_balanced_months: int
    double_entry_balance_rate: ConfidenceInterval | None
    zero_regression_months: int
    zero_regression_rate: ConfidenceInterval | None
    finding_resolution_hits: int
    finding_resolution_rate: ConfidenceInterval | None
    error_resolution_hits: int
    error_resolution_rate: ConfidenceInterval | None
    accepted_cause_hits: int
    accepted_cause_total: int
    accepted_cause_accuracy: ConfidenceInterval | None
    unseen_detected_hits: int
    unseen_resolved_hits: int
    unseen_error_detection_rate: ConfidenceInterval | None
    total_false_positive_clean_lines: int
    total_false_positive_cents: int
    harmed_months: int
    total_initial_distance_cents: int
    total_residual_distance_cents: int
    seed_residual_distance_cents_bootstrap: ConfidenceInterval | None
    by_error_kind: dict[str, ErrorKindStats]


@dataclass(frozen=True)
class EvalLogSummary:
    log_path: str
    task: str
    model: str
    status: str
    created: str
    sample_count: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    metrics: AggregateMetrics


def wilson_interval(successes: int, total: int, *, z: float = Z_95) -> ConfidenceInterval | None:
    if total <= 0:
        return None
    if successes < 0 or successes > total:
        raise ValueError(f"successes {successes} must be within 0..{total}")
    proportion = successes / total
    z_sq = z * z
    denom = 1.0 + z_sq / total
    center = (proportion + z_sq / (2.0 * total)) / denom
    half = (z * math.sqrt((proportion * (1.0 - proportion)) / total + z_sq / (4.0 * total * total))) / denom
    return ConfidenceInterval(
        point=proportion,
        lower=max(0.0, center - half),
        upper=min(1.0, center + half),
        n=total,
        method="wilson_95",
    )


def bootstrap_interval(
    values: Sequence[float],
    *,
    resamples: int = 2000,
    seed: int = 2025,
    alpha: float = 0.05,
) -> ConfidenceInterval | None:
    count = len(values)
    if count == 0:
        return None
    point = sum(values) / count
    if count == 1:
        return ConfidenceInterval(point=point, lower=point, upper=point, n=1, method="bootstrap_95")
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        sample_sum = sum(values[rng.randrange(count)] for _ in range(count))
        means.append(sample_sum / count)
    means.sort()
    low_index = max(0, min(resamples - 1, int(math.floor((alpha / 2.0) * resamples))))
    high_index = max(0, min(resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * resamples)) - 1))
    return ConfidenceInterval(
        point=point,
        lower=means[low_index],
        upper=means[high_index],
        n=count,
        method="bootstrap_95",
    )


def summarize_verdicts(verdicts: Sequence[ReplayVerdict]) -> AggregateMetrics:
    by_seed: dict[int, list[ReplayVerdict]] = defaultdict(list)
    for verdict in verdicts:
        by_seed[verdict.seed].append(verdict)

    month_count = len(verdicts)
    clean_verdicts = [verdict for verdict in verdicts if verdict.expected_error_count == 0]
    error_verdicts = [verdict for verdict in verdicts if verdict.expected_error_count > 0]

    exact_close_months = sum(1 for verdict in verdicts if verdict.exact_close)
    exact_close_error_months = sum(1 for verdict in error_verdicts if verdict.exact_close)
    clean_month_exact_pass_count = sum(1 for verdict in clean_verdicts if verdict.exact_close)
    clean_month_false_alarm_count = sum(1 for verdict in clean_verdicts if verdict.clean_month_false_alarm)
    double_entry_balanced_months = sum(1 for verdict in verdicts if verdict.double_entry_balanced)
    zero_regression_months = sum(1 for verdict in verdicts if verdict.zero_new_regressions)

    total_expected_errors = sum(verdict.expected_error_count for verdict in verdicts)
    error_resolution_hits = sum(verdict.resolved_error_count for verdict in verdicts)
    total_expected_open = sum(verdict.expected_open_count for verdict in verdicts)
    finding_resolution_hits = sum(verdict.resolved_open_count for verdict in verdicts)
    total_expected_unseen = sum(verdict.expected_unseen_count for verdict in verdicts)
    unseen_detected_hits = sum(verdict.detected_unseen_count for verdict in verdicts)
    unseen_resolved_hits = sum(verdict.resolved_unseen_count for verdict in verdicts)
    accepted_cause_hits = sum(verdict.accepted_cause_hits for verdict in verdicts)
    accepted_cause_total = sum(verdict.accepted_cause_total for verdict in verdicts)

    total_false_positive_clean_lines = sum(verdict.false_positive_clean_lines for verdict in verdicts)
    total_false_positive_cents = sum(verdict.false_positive_cents for verdict in verdicts)
    harmed_months = sum(1 for verdict in verdicts if verdict.harmed)
    total_initial_distance_cents = sum(verdict.initial_distance_cents for verdict in verdicts)
    total_residual_distance_cents = sum(verdict.residual_distance_cents for verdict in verdicts)

    seed_exact_rates = [
        sum(1 for verdict in seed_verdicts if verdict.exact_close) / len(seed_verdicts)
        for _, seed_verdicts in sorted(by_seed.items())
    ]
    seed_residual_cents = [
        float(sum(verdict.residual_distance_cents for verdict in seed_verdicts))
        for _, seed_verdicts in sorted(by_seed.items())
    ]

    kind_buckets: dict[str, list] = defaultdict(list)
    for verdict in verdicts:
        for item in verdict.error_results:
            kind_buckets[item.label].append(item)
    by_error_kind: dict[str, ErrorKindStats] = {}
    for label in sorted(kind_buckets):
        items = kind_buckets[label]
        total = len(items)
        detected = sum(1 for item in items if item.detected)
        resolved = sum(1 for item in items if item.resolved)
        fully_correct = sum(1 for item in items if item.fully_correct)
        by_error_kind[label] = ErrorKindStats(
            label=label,
            rules_outcome=items[0].rules_outcome,
            total=total,
            detected=detected,
            resolved=resolved,
            fully_correct=fully_correct,
            resolution_ci=wilson_interval(fully_correct, total),
        )

    return AggregateMetrics(
        seed_count=len(by_seed),
        month_count=month_count,
        clean_month_count=len(clean_verdicts),
        error_month_count=len(error_verdicts),
        total_expected_errors=total_expected_errors,
        total_expected_open=total_expected_open,
        total_expected_unseen=total_expected_unseen,
        exact_close_months=exact_close_months,
        exact_close_rate=wilson_interval(exact_close_months, month_count),
        seed_exact_close_bootstrap=bootstrap_interval(seed_exact_rates),
        exact_close_error_months=exact_close_error_months,
        error_month_exact_close_rate=wilson_interval(exact_close_error_months, len(error_verdicts)),
        clean_month_exact_pass_count=clean_month_exact_pass_count,
        clean_month_false_alarm_count=clean_month_false_alarm_count,
        clean_month_false_alarm_rate=wilson_interval(clean_month_false_alarm_count, len(clean_verdicts)),
        double_entry_balanced_months=double_entry_balanced_months,
        double_entry_balance_rate=wilson_interval(double_entry_balanced_months, month_count),
        zero_regression_months=zero_regression_months,
        zero_regression_rate=wilson_interval(zero_regression_months, month_count),
        finding_resolution_hits=finding_resolution_hits,
        finding_resolution_rate=wilson_interval(finding_resolution_hits, total_expected_open),
        error_resolution_hits=error_resolution_hits,
        error_resolution_rate=wilson_interval(error_resolution_hits, total_expected_errors),
        accepted_cause_hits=accepted_cause_hits,
        accepted_cause_total=accepted_cause_total,
        accepted_cause_accuracy=wilson_interval(accepted_cause_hits, accepted_cause_total),
        unseen_detected_hits=unseen_detected_hits,
        unseen_resolved_hits=unseen_resolved_hits,
        unseen_error_detection_rate=wilson_interval(unseen_resolved_hits, total_expected_unseen),
        total_false_positive_clean_lines=total_false_positive_clean_lines,
        total_false_positive_cents=total_false_positive_cents,
        harmed_months=harmed_months,
        total_initial_distance_cents=total_initial_distance_cents,
        total_residual_distance_cents=total_residual_distance_cents,
        seed_residual_distance_cents_bootstrap=bootstrap_interval(seed_residual_cents),
        by_error_kind=by_error_kind,
    )


def summarize_eval_log(log_or_path: Path | str | EvalLog) -> EvalLogSummary:
    eval_log = log_or_path if isinstance(log_or_path, EvalLog) else read_eval_log(str(log_or_path))
    verdicts: list[ReplayVerdict] = []
    for sample in eval_log.samples or ():
        scores = sample.scores or {}
        for score in scores.values():
            if score.metadata and "verdict" in score.metadata:
                verdicts.append(verdict_from_plain(score.metadata["verdict"]))
                break
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    if eval_log.stats and eval_log.stats.model_usage:
        for usage in eval_log.stats.model_usage.values():
            input_tokens += usage.input_tokens or 0
            output_tokens += usage.output_tokens or 0
            total_tokens += usage.total_tokens or 0
    log_path = str(log_or_path) if not isinstance(log_or_path, EvalLog) else (eval_log.location or "")
    return EvalLogSummary(
        log_path=log_path,
        task=eval_log.eval.task if eval_log.eval else "",
        model=eval_log.eval.model if eval_log.eval else "",
        status=eval_log.status,
        created=eval_log.eval.created if eval_log.eval else "",
        sample_count=len(verdicts),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        metrics=summarize_verdicts(verdicts),
    )


def _ci_to_plain(interval: ConfidenceInterval | None) -> dict | None:
    if interval is None:
        return None
    return {
        "point": round(interval.point, 6),
        "lower": round(interval.lower, 6),
        "upper": round(interval.upper, 6),
        "n": interval.n,
        "method": interval.method,
    }


def metrics_to_plain(metrics: AggregateMetrics) -> dict:
    return {
        "seed_count": metrics.seed_count,
        "month_count": metrics.month_count,
        "clean_month_count": metrics.clean_month_count,
        "error_month_count": metrics.error_month_count,
        "total_expected_errors": metrics.total_expected_errors,
        "total_expected_open": metrics.total_expected_open,
        "total_expected_unseen": metrics.total_expected_unseen,
        "exact_close_months": metrics.exact_close_months,
        "exact_close_rate": _ci_to_plain(metrics.exact_close_rate),
        "seed_exact_close_bootstrap": _ci_to_plain(metrics.seed_exact_close_bootstrap),
        "exact_close_error_months": metrics.exact_close_error_months,
        "error_month_exact_close_rate": _ci_to_plain(metrics.error_month_exact_close_rate),
        "clean_month_exact_pass_count": metrics.clean_month_exact_pass_count,
        "clean_month_false_alarm_count": metrics.clean_month_false_alarm_count,
        "clean_month_false_alarm_rate": _ci_to_plain(metrics.clean_month_false_alarm_rate),
        "double_entry_balanced_months": metrics.double_entry_balanced_months,
        "double_entry_balance_rate": _ci_to_plain(metrics.double_entry_balance_rate),
        "zero_regression_months": metrics.zero_regression_months,
        "zero_regression_rate": _ci_to_plain(metrics.zero_regression_rate),
        "finding_resolution_hits": metrics.finding_resolution_hits,
        "finding_resolution_rate": _ci_to_plain(metrics.finding_resolution_rate),
        "error_resolution_hits": metrics.error_resolution_hits,
        "error_resolution_rate": _ci_to_plain(metrics.error_resolution_rate),
        "accepted_cause_hits": metrics.accepted_cause_hits,
        "accepted_cause_total": metrics.accepted_cause_total,
        "accepted_cause_accuracy": _ci_to_plain(metrics.accepted_cause_accuracy),
        "unseen_detected_hits": metrics.unseen_detected_hits,
        "unseen_resolved_hits": metrics.unseen_resolved_hits,
        "unseen_error_detection_rate": _ci_to_plain(metrics.unseen_error_detection_rate),
        "total_false_positive_clean_lines": metrics.total_false_positive_clean_lines,
        "total_false_positive_cents": metrics.total_false_positive_cents,
        "harmed_months": metrics.harmed_months,
        "total_initial_distance_cents": metrics.total_initial_distance_cents,
        "total_residual_distance_cents": metrics.total_residual_distance_cents,
        "seed_residual_distance_cents_bootstrap": _ci_to_plain(metrics.seed_residual_distance_cents_bootstrap),
        "by_error_kind": {
            label: {
                "rules_outcome": stats.rules_outcome,
                "total": stats.total,
                "detected": stats.detected,
                "resolved": stats.resolved,
                "fully_correct": stats.fully_correct,
                "resolution_ci": _ci_to_plain(stats.resolution_ci),
            }
            for label, stats in metrics.by_error_kind.items()
        },
    }


def log_summary_to_plain(summary: EvalLogSummary) -> dict:
    return {
        "log_path": summary.log_path,
        "task": summary.task,
        "model": summary.model,
        "status": summary.status,
        "created": summary.created,
        "sample_count": summary.sample_count,
        "input_tokens": summary.input_tokens,
        "output_tokens": summary.output_tokens,
        "total_tokens": summary.total_tokens,
        "metrics": metrics_to_plain(summary.metrics),
    }


def _fmt_pct_ci(interval: ConfidenceInterval | None) -> str:
    if interval is None:
        return "n/a"
    return f"{interval.point * 100:.1f}% [{interval.lower * 100:.1f}%, {interval.upper * 100:.1f}%]"


def format_metrics_markdown(label: str, metrics: AggregateMetrics) -> str:
    lines = [
        f"## {label}",
        "",
        "| Metric | Value | 95% CI |",
        "| --- | --- | --- |",
        f"| Seeds / Months | {metrics.seed_count} seeds / {metrics.month_count} months ({metrics.error_month_count} error, {metrics.clean_month_count} clean) | — |",
        f"| Exact close (all months) | {metrics.exact_close_months}/{metrics.month_count} | {_fmt_pct_ci(metrics.exact_close_rate)} (Wilson) |",
        f"| Exact close (seed-clustered) | {metrics.seed_count} seeds | {_fmt_pct_ci(metrics.seed_exact_close_bootstrap)} (Bootstrap) |",
        f"| Exact close (error months) | {metrics.exact_close_error_months}/{metrics.error_month_count} | {_fmt_pct_ci(metrics.error_month_exact_close_rate)} |",
        f"| Clean-month false alarms | {metrics.clean_month_false_alarm_count}/{metrics.clean_month_count} | {_fmt_pct_ci(metrics.clean_month_false_alarm_rate)} |",
        f"| Double-entry balanced | {metrics.double_entry_balanced_months}/{metrics.month_count} | {_fmt_pct_ci(metrics.double_entry_balance_rate)} |",
        f"| Zero new regressions | {metrics.zero_regression_months}/{metrics.month_count} | {_fmt_pct_ci(metrics.zero_regression_rate)} |",
        f"| Open-finding resolution | {metrics.finding_resolution_hits}/{metrics.total_expected_open} | {_fmt_pct_ci(metrics.finding_resolution_rate)} |",
        f"| All post-rules error resolution | {metrics.error_resolution_hits}/{metrics.total_expected_errors} | {_fmt_pct_ci(metrics.error_resolution_rate)} |",
        f"| Accepted-cause accuracy | {metrics.accepted_cause_hits}/{metrics.accepted_cause_total} | {_fmt_pct_ci(metrics.accepted_cause_accuracy)} |",
        f"| Unseen-error resolution | {metrics.unseen_resolved_hits}/{metrics.total_expected_unseen} (cited: {metrics.unseen_detected_hits}) | {_fmt_pct_ci(metrics.unseen_error_detection_rate)} |",
        f"| False-positive clean lines | {metrics.total_false_positive_clean_lines} (${dollars(metrics.total_false_positive_cents)}) | harmed months: {metrics.harmed_months} |",
        f"| Residual ledger distance | ${dollars(metrics.total_residual_distance_cents)} of ${dollars(metrics.total_initial_distance_cents)} | — |",
        "",
        "| Error Kind | Rules Outcome | Detected | Resolved | Fully Correct | 95% CI (Wilson) |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for stats in metrics.by_error_kind.values():
        lines.append(
            f"| `{stats.label}` | {stats.rules_outcome} | {stats.detected}/{stats.total} | "
            f"{stats.resolved}/{stats.total} | {stats.fully_correct}/{stats.total} | {_fmt_pct_ci(stats.resolution_ci)} |"
        )
    return "\n".join(lines)


def format_log_summaries_markdown(summaries: Sequence[EvalLogSummary]) -> str:
    lines = [
        "| Task | Model | Status | Months | Exact Close (95% Wilson CI) | Open Findings | Unseen Resolved | Accepted Cause | Clean False Alarms | Regressions | Residual ($) |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- | --- | ---: | ---: |",
    ]
    for summary in summaries:
        metrics = summary.metrics
        run_name = summary.task or (Path(summary.log_path).name if summary.log_path else "unknown")
        regressions = metrics.month_count - metrics.zero_regression_months
        lines.append(
            f"| `{run_name}` | `{summary.model}` | {summary.status} | {metrics.month_count} | "
            f"{metrics.exact_close_months}/{metrics.month_count} ({_fmt_pct_ci(metrics.exact_close_rate)}) | "
            f"{metrics.finding_resolution_hits}/{metrics.total_expected_open} | "
            f"{metrics.unseen_resolved_hits}/{metrics.total_expected_unseen} | "
            f"{metrics.accepted_cause_hits}/{metrics.accepted_cause_total} | "
            f"{metrics.clean_month_false_alarm_count}/{metrics.clean_month_count} | "
            f"{regressions} | {dollars(metrics.total_residual_distance_cents)} |"
        )
    return "\n".join(lines)
