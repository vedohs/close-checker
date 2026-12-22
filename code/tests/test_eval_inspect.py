"""End-to-end offline Inspect AI tests using mockllm/model across oracle, mechanical baseline, broken control, and CLI commands."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from inspect_ai.model import ChatMessageSystem

from close_checker_eval.__main__ import _broken_control_response, main as cli_main
from close_checker_eval.dataset import SYSTEM_PROMPT, build_dataset, default_case_loader
from close_checker_eval.mechanical_baseline import solve_month_mechanically
from close_checker_eval.replay import oracle_submission_for_month, submission_to_json
from close_checker_eval.report import format_log_summaries_markdown, summarize_eval_log
from close_checker_eval.task import build_mock_model_output, close_checker_task, run_mock_eval


class OfflineInspectEvaluation(unittest.TestCase):
    def _responses_for(self, seeds: tuple[int, ...], mode: str) -> dict[str, str]:
        loader = default_case_loader()
        dataset = build_dataset("dev", seeds=seeds, case_loader=loader)
        mapping: dict[str, str] = {}
        for sample in dataset:
            seed = int(sample.metadata["seed"])
            month = int(sample.metadata["month"])
            fixture = loader(seed)
            month_close = fixture.year_close.months[month - 1]
            if mode == "oracle":
                response = submission_to_json(oracle_submission_for_month(fixture, month))
            elif mode == "mechanical":
                response = submission_to_json(solve_month_mechanically(fixture.books_after_rules, month_close))
            else:
                response = _broken_control_response(fixture, month)
            mapping[str(sample.input)] = response
        return mapping

    def test_oracle_mechanical_and_broken_control_end_to_end_via_mockllm(self):
        seeds = (0,)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            oracle_log = run_mock_eval(
                close_checker_task(split="dev", seeds=seeds, name="close_checker_test_oracle"),
                self._responses_for(seeds, "oracle"),
                log_dir=root / "oracle",
            )
            self.assertEqual(oracle_log.status, "success")
            oracle_summary = summarize_eval_log(Path(oracle_log.location))
            self.assertEqual(oracle_summary.metrics.month_count, 12)
            self.assertEqual(oracle_summary.metrics.exact_close_months, 12)
            self.assertEqual(oracle_summary.metrics.total_residual_distance_cents, 0)
            self.assertEqual(oracle_summary.metrics.unseen_resolved_hits, 2)
            self.assertEqual(oracle_summary.metrics.clean_month_false_alarm_count, 0)
            self.assertEqual(oracle_summary.metrics.zero_regression_months, 12)

            mech_log = run_mock_eval(
                close_checker_task(split="dev", seeds=seeds, name="close_checker_test_mechanical"),
                self._responses_for(seeds, "mechanical"),
                log_dir=root / "mechanical",
            )
            self.assertEqual(mech_log.status, "success")
            mech_summary = summarize_eval_log(Path(mech_log.location))
            self.assertGreater(mech_summary.metrics.exact_close_months, 0)
            self.assertLess(mech_summary.metrics.exact_close_months, 12)
            self.assertEqual(mech_summary.metrics.error_resolution_hits, 5)
            self.assertEqual(mech_summary.metrics.total_expected_errors, 8)
            self.assertEqual(mech_summary.metrics.unseen_resolved_hits, 0)
            self.assertEqual(mech_summary.metrics.clean_month_false_alarm_count, 0)
            self.assertEqual(mech_summary.metrics.zero_regression_months, 12)

            broken_log = run_mock_eval(
                close_checker_task(split="dev", seeds=seeds, name="close_checker_test_broken"),
                self._responses_for(seeds, "broken"),
                log_dir=root / "broken",
            )
            self.assertEqual(broken_log.status, "success")
            broken_summary = summarize_eval_log(Path(broken_log.location))
            self.assertEqual(broken_summary.metrics.exact_close_months, 0)
            self.assertGreater(broken_summary.metrics.total_residual_distance_cents, 0)
            self.assertGreater(broken_summary.metrics.clean_month_false_alarm_count, 0)

            table = format_log_summaries_markdown([oracle_summary, mech_summary, broken_summary])
            self.assertIn("close_checker_test_oracle", table)
            self.assertIn("close_checker_test_mechanical", table)
            self.assertIn("close_checker_test_broken", table)

    def test_solver_injects_system_prompt_without_leaking_answer_key(self):
        seen_messages: list[list] = []
        fixture = default_case_loader()(0)
        oracle_text = submission_to_json(oracle_submission_for_month(fixture, 1))

        def capture_responder(messages, tools, tool_choice, config):
            seen_messages.append(messages)
            return build_mock_model_output(oracle_text, input_chars=4000)

        with tempfile.TemporaryDirectory() as tmp:
            from inspect_ai import eval as inspect_eval
            from close_checker_eval.task import ensure_writable_trace_file

            ensure_writable_trace_file(Path(tmp))
            logs = inspect_eval(
                close_checker_task(split="dev", seeds=(0,), months=(1,)),
                model="mockllm/model",
                model_args={"custom_outputs": capture_responder},
                log_dir=tmp,
                log_realtime=False,
                display="none",
            )
            self.assertEqual(logs[0].status, "success")
            self.assertEqual(len(seen_messages), 1)
            self.assertIsInstance(seen_messages[0][0], ChatMessageSystem)
            self.assertEqual(seen_messages[0][0].content, SYSTEM_PROMPT)
            joined = "\n".join(str(msg.content) for msg in seen_messages[0])
            self.assertNotIn("answer_key", joined)
            self.assertNotIn("clean_books", joined)

    def test_cli_baseline_smoke_and_summary_run_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline_json = root / "baseline.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(["baseline", "--split", "dev", "--seeds", "2", "--format", "json", "--out", str(baseline_json)]),
                    0,
                )
            baseline_data = json.loads(baseline_json.read_text())
            self.assertEqual(baseline_data["seed_count"], 2)
            self.assertEqual(baseline_data["error_resolution_hits"], 10)
            self.assertEqual(baseline_data["total_expected_errors"], 16)

            smoke_dir = root / "smoke"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(["smoke", "--seeds", "1", "--out", str(smoke_dir), "--format", "json"]),
                    0,
                )
            smoke_data = json.loads((smoke_dir / "smoke_summary.json").read_text())
            self.assertTrue(all(smoke_data["checks"].values()))

            summary_json = root / "summary.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    cli_main(["summary", str(smoke_dir), "--format", "json", "--out", str(summary_json)]),
                    0,
                )
            summary_rows = json.loads(summary_json.read_text())
            self.assertEqual(len(summary_rows), 3)


if __name__ == "__main__":
    unittest.main()
