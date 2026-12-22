"""Command line for close_checker_eval: run the zero-LLM mechanical baseline, execute offline Inspect mock smoke verification, or summarize .eval logs."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from close_checker_eval.dataset import YearFixture, build_dataset, default_case_loader, seeds_for_split
from close_checker_eval.mechanical_baseline import evaluate_mechanical_baseline, solve_month_mechanically
from close_checker_eval.replay import oracle_submission_for_month, submission_to_json
from close_checker_eval.report import (
    EvalLogSummary,
    format_log_summaries_markdown,
    format_metrics_markdown,
    log_summary_to_plain,
    metrics_to_plain,
    summarize_eval_log,
    summarize_verdicts,
)
from close_checker_eval.task import close_checker_task, run_mock_eval


def _broken_control_response(fixture: YearFixture, month: int) -> str:
    oracle = oracle_submission_for_month(fixture, month)
    if not oracle.corrections:
        entry = next(entry for entry in fixture.books_after_rules.entries if entry.date.month == month)
        return json.dumps(
            {
                "corrections": [
                    {
                        "cause": "not_recorded",
                        "cited_entry_ids": [entry.id],
                        "cited_bank_line_ids": [],
                        "explanation": "Broken control false alarm on clean month.",
                        "entries": [
                            {
                                "date": entry.date.isoformat(),
                                "memo": "Broken control spurious entry",
                                "lines": [
                                    {
                                        "account": "professional_fees",
                                        "function": "management",
                                        "award": None,
                                        "budget_line": None,
                                        "net_debit_cents": 500,
                                    },
                                    {
                                        "account": "operating_checking",
                                        "function": None,
                                        "award": None,
                                        "budget_line": None,
                                        "net_debit_cents": -500,
                                    },
                                ],
                            }
                        ],
                    }
                ]
            },
            separators=(",", ":"),
        )
    variant = month % 4
    if variant == 0:
        return "not valid json {{"
    if variant == 1:
        first = oracle.corrections[0]
        bad_entry = first.entries[0]
        return json.dumps(
            {
                "corrections": [
                    {
                        "cause": first.cause,
                        "cited_entry_ids": list(first.cited_entry_ids),
                        "cited_bank_line_ids": list(first.cited_bank_line_ids),
                        "explanation": "Broken control unbalanced entry.",
                        "entries": [
                            {
                                "date": bad_entry.date.isoformat(),
                                "memo": bad_entry.memo,
                                "lines": [
                                    {
                                        "account": bad_entry.lines[0].coding.account,
                                        "function": bad_entry.lines[0].coding.function,
                                        "award": bad_entry.lines[0].coding.award,
                                        "budget_line": bad_entry.lines[0].coding.budget_line,
                                        "net_debit_cents": bad_entry.lines[0].net_debit_cents + 1,
                                    },
                                    *[
                                        {
                                            "account": line.coding.account,
                                            "function": line.coding.function,
                                            "award": line.coding.award,
                                            "budget_line": line.coding.budget_line,
                                            "net_debit_cents": line.net_debit_cents,
                                        }
                                        for line in bad_entry.lines[1:]
                                    ],
                                ],
                            }
                        ],
                    }
                ]
            },
            separators=(",", ":"),
        )
    if variant == 2:
        duplicated = json.loads(submission_to_json(oracle))
        duplicated["corrections"].append(duplicated["corrections"][0])
        return json.dumps(duplicated, separators=(",", ":"))
    wrong_cause = json.loads(submission_to_json(oracle))
    wrong_cause["corrections"][0]["cause"] = "over_budget_line"
    return json.dumps(wrong_cause, separators=(",", ":"))


def _parse_seeds_argument(split: str, count: int | None, seed_list: str | None) -> tuple[int, ...]:
    if seed_list:
        return tuple(int(part.strip()) for part in seed_list.split(",") if part.strip())
    return seeds_for_split(split, count)


def _run_baseline(arguments: argparse.Namespace) -> int:
    seeds = _parse_seeds_argument(arguments.split, arguments.seeds, arguments.seed_list)
    verdicts = evaluate_mechanical_baseline(split=arguments.split, seeds=seeds)
    metrics = summarize_verdicts(verdicts)
    if arguments.format == "json":
        rendered = json.dumps(metrics_to_plain(metrics), indent=2)
    else:
        rendered = format_metrics_markdown(f"Mechanical Baseline ({arguments.split}, {len(seeds)} seeds)", metrics)
    if arguments.out:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(rendered + "\n")
    print(rendered)
    return 0


def _run_smoke(arguments: argparse.Namespace) -> int:
    seeds = _parse_seeds_argument(arguments.split, arguments.seeds, arguments.seed_list)
    loader = default_case_loader()
    dataset = build_dataset(split=arguments.split, seeds=seeds, case_loader=loader)

    oracle_responses: dict[str, str] = {}
    mechanical_responses: dict[str, str] = {}
    broken_responses: dict[str, str] = {}

    for sample in dataset:
        seed = int(sample.metadata["seed"])
        month = int(sample.metadata["month"])
        fixture = loader(seed)
        month_close = fixture.year_close.months[month - 1]
        key = str(sample.input)
        oracle_responses[key] = submission_to_json(oracle_submission_for_month(fixture, month))
        mechanical_responses[key] = submission_to_json(solve_month_mechanically(fixture.books_after_rules, month_close))
        broken_responses[key] = _broken_control_response(fixture, month)

    out_dir: Path = arguments.out
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = (
        ("oracle", oracle_responses),
        ("mechanical", mechanical_responses),
        ("broken_control", broken_responses),
    )
    summaries: list[EvalLogSummary] = []
    by_name: dict[str, EvalLogSummary] = {}
    for run_name, responses in runs:
        run_dir = out_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        for stale in run_dir.glob("*.eval"):
            stale.unlink()
        task_obj = close_checker_task(
            split=arguments.split,
            seeds=seeds,
            case_loader=loader,
            name=f"close_checker_{arguments.split}_{run_name}",
        )
        eval_log = run_mock_eval(task_obj, responses, log_dir=run_dir)
        summary = summarize_eval_log(Path(eval_log.location))
        summaries.append(summary)
        by_name[run_name] = summary

    oracle_m = by_name["oracle"].metrics
    mech_m = by_name["mechanical"].metrics
    broken_m = by_name["broken_control"].metrics

    checks = {
        "oracle_pass": (
            oracle_m.exact_close_months == oracle_m.month_count
            and oracle_m.total_residual_distance_cents == 0
            and oracle_m.unseen_resolved_hits == oracle_m.total_expected_unseen
            and oracle_m.zero_regression_months == oracle_m.month_count
        ),
        "mechanical_partial": (
            0 < mech_m.exact_close_months < mech_m.month_count
            and 0 < mech_m.error_resolution_hits < mech_m.total_expected_errors
            and mech_m.unseen_resolved_hits == 0
            and mech_m.clean_month_false_alarm_count == 0
            and mech_m.zero_regression_months == mech_m.month_count
        ),
        "broken_control_fail": (
            broken_m.exact_close_months == 0
            and broken_m.total_residual_distance_cents > 0
        ),
    }

    if arguments.format == "json":
        rendered = json.dumps(
            {
                "seeds": list(seeds),
                "checks": checks,
                "runs": {name: log_summary_to_plain(summary) for name, summary in by_name.items()},
            },
            indent=2,
        )
    else:
        sections = [
            f"# Offline Inspect Smoke Check (seeds={list(seeds)}, {len(dataset)} month samples)",
            "",
            format_log_summaries_markdown(summaries),
            "",
            "## Smoke Gate Assertions",
            "",
            *[f"- `{name}`: {'PASS' if passed else 'FAIL'}" for name, passed in checks.items()],
        ]
        rendered = "\n".join(sections)

    (out_dir / ("smoke_summary.json" if arguments.format == "json" else "smoke_summary.md")).write_text(rendered + "\n")
    print(rendered)
    return 0 if all(checks.values()) else 1


def _collect_eval_log_paths(paths: Sequence[Path]) -> list[Path]:
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found.extend(sorted(path.rglob("*.eval")))
        elif path.is_file() and path.suffix == ".eval":
            found.append(path)
        else:
            raise FileNotFoundError(f"expected .eval file or directory, got: {path}")
    return found


def _run_summary(arguments: argparse.Namespace) -> int:
    log_paths = _collect_eval_log_paths(arguments.logs)
    if not log_paths:
        print("No .eval log files found.", file=sys.stderr)
        return 1
    summaries = [summarize_eval_log(path) for path in log_paths]
    if arguments.format == "json":
        rendered = json.dumps([log_summary_to_plain(summary) for summary in summaries], indent=2)
    else:
        rendered = format_log_summaries_markdown(summaries)
    if arguments.out:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(rendered + "\n")
    print(rendered)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="close_checker_eval", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    baseline_cmd = commands.add_parser("baseline", help="run the deterministic mechanical baseline across seeds")
    baseline_cmd.add_argument("--split", default="dev", choices=("dev", "held_out", "sealed_reserve"))
    baseline_cmd.add_argument("--seeds", type=int, default=20, help="number of seeds from the split")
    baseline_cmd.add_argument("--seed-list", type=str, default=None, help="comma-separated explicit seed list")
    baseline_cmd.add_argument("--format", choices=("markdown", "json"), default="markdown")
    baseline_cmd.add_argument("--out", type=Path, default=None)

    smoke_cmd = commands.add_parser("smoke", help="run offline Inspect AI mock smoke test (oracle, mechanical, broken_control)")
    smoke_cmd.add_argument("--split", default="dev", choices=("dev", "held_out", "sealed_reserve"))
    smoke_cmd.add_argument("--seeds", type=int, default=2, help="number of seeds for offline smoke check")
    smoke_cmd.add_argument("--seed-list", type=str, default=None, help="comma-separated explicit seed list")
    smoke_cmd.add_argument("--out", type=Path, default=Path("../runs/eval-smoke"))
    smoke_cmd.add_argument("--format", choices=("markdown", "json"), default="markdown")

    summary_cmd = commands.add_parser("summary", help="summarize Inspect .eval logs into Markdown or JSON")
    summary_cmd.add_argument("logs", nargs="+", type=Path)
    summary_cmd.add_argument("--format", choices=("markdown", "json"), default="markdown")
    summary_cmd.add_argument("--out", type=Path, default=None)

    arguments = parser.parse_args(argv)
    if arguments.command == "baseline":
        return _run_baseline(arguments)
    if arguments.command == "smoke":
        return _run_smoke(arguments)
    return _run_summary(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
