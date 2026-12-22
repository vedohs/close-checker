"""Tests deterministic ledger replay, oracle zero-cent tie-out, paired broken controls, mechanical baseline split, and statistical CIs."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from datetime import date

from hypothesis import given
from hypothesis import strategies as st

from close_checker.answer_key import AnswerKey, SeededError
from close_checker.books import BankLine, Books
from close_checker.close import MonthClose, YearClose, close_year
from close_checker.findings import Finding
from close_checker.generator import Generated, generate
from close_checker.ledger import Coding, Entry, Line, Payment, credit, debit
from close_checker_eval.dataset import build_year_fixture, load_generated_year
from close_checker_eval.mechanical_baseline import evaluate_mechanical_baseline, solve_month_mechanically
from close_checker_eval.replay import (
    ParsedSubmission,
    ProposedCorrection,
    _new_regressions_after_replay,
    expected_errors_for_month,
    oracle_submission_for_month,
    parse_submission,
    replay_month_submission,
    submission_to_json,
    verdict_from_plain,
    verdict_to_plain,
)
from close_checker_eval.report import bootstrap_interval, summarize_verdicts, wilson_interval


class OracleReplay(unittest.TestCase):
    def test_oracle_closes_every_month_to_zero_cents_with_zero_regressions(self):
        for seed in (0, 1, 2):
            fixture = load_generated_year(seed)
            for month in range(1, 13):
                for date_on_original in (True, False):
                    oracle = oracle_submission_for_month(fixture, month, date_on_original=date_on_original)
                    raw_json = submission_to_json(oracle)
                    verdict = replay_month_submission(fixture, month, raw_json)
                    self.assertTrue(verdict.parse_ok, (seed, month))
                    self.assertTrue(verdict.exact_close, (seed, month, date_on_original, verdict))
                    self.assertTrue(verdict.double_entry_balanced, (seed, month))
                    self.assertTrue(verdict.zero_new_regressions, (seed, month, verdict.new_regressions))
                    self.assertEqual(verdict.residual_distance_cents, 0, (seed, month))
                    self.assertEqual(verdict.false_positive_clean_lines, 0, (seed, month))
                    self.assertFalse(verdict.clean_month_false_alarm, (seed, month))
                    self.assertFalse(verdict.harmed, (seed, month))
                    if verdict.expected_error_count > 0:
                        self.assertEqual(verdict.accepted_cause_accuracy, 1.0, (seed, month))
                    else:
                        self.assertIsNone(verdict.accepted_cause_accuracy, (seed, month))
                    if verdict.expected_unseen_count > 0:
                        self.assertEqual(verdict.unseen_error_detection_rate, 1.0, (seed, month))
                    else:
                        self.assertIsNone(verdict.unseen_error_detection_rate, (seed, month))

    def test_fenced_json_oracle_and_verdict_serialization_roundtrip(self):
        fixture = load_generated_year(0)
        month = next(m for m in range(1, 13) if expected_errors_for_month(fixture, m))
        fenced = f"```json\n{submission_to_json(oracle_submission_for_month(fixture, month))}\n```"
        verdict = replay_month_submission(fixture, month, fenced)
        self.assertTrue(verdict.exact_close)
        self.assertEqual(verdict_from_plain(verdict_to_plain(verdict)), verdict)

    def test_original_date_correction_clears_rule_four_finding_on_replay(self):
        fixture = load_generated_year(0)
        outside_purpose = next(
            error
            for error in fixture.generated.answer_key.errors
            if (error.kind, error.variant) == ("charged_to_wrong_award", "outside_purpose")
        )
        oracle = oracle_submission_for_month(fixture, outside_purpose.month, date_on_original=True)
        entries = [entry for corr in oracle.corrections for entry in corr.entries]
        replayed = replace(fixture.books_after_rules, entries=(*fixture.books_after_rules.entries, *entries))
        month_findings = close_year(replayed).months[outside_purpose.month - 1].findings
        self.assertEqual(month_findings, ())


class BrokenControlsRejected(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = load_generated_year(0)
        cls.error_by_pair = {
            (error.kind, error.variant): error for error in cls.fixture.generated.answer_key.errors
        }
        cls.clean_month = next(
            month for month in range(1, 13) if not expected_errors_for_month(cls.fixture, month)
        )

    def test_unbalanced_entry_is_rejected(self):
        error = self.error_by_pair[("amount_keyed_wrong", None)]
        oracle = oracle_submission_for_month(self.fixture, error.month)
        plain = json.loads(submission_to_json(oracle))
        plain["corrections"][0]["entries"][0]["lines"][0]["net_debit_cents"] += 1
        verdict = replay_month_submission(self.fixture, error.month, json.dumps(plain))
        self.assertFalse(verdict.exact_close)
        self.assertFalse(verdict.double_entry_balanced)
        self.assertEqual(verdict.unbalanced_entry_count, 1)

    def test_wrong_account_is_rejected_and_counts_false_positive_clean_line(self):
        error = self.error_by_pair[("bank_fee_not_recorded", None)]
        oracle = oracle_submission_for_month(self.fixture, error.month)
        plain = json.loads(submission_to_json(oracle))
        for line in plain["corrections"][0]["entries"][0]["lines"]:
            if line["account"] == "bank_and_processing_fees":
                line["account"] = "professional_fees"
        verdict = replay_month_submission(self.fixture, error.month, json.dumps(plain))
        self.assertFalse(verdict.exact_close)
        self.assertTrue(verdict.double_entry_balanced)
        self.assertGreater(verdict.residual_distance_cents, 0)
        self.assertGreaterEqual(verdict.false_positive_clean_lines, 1)

    def test_regression_inducing_missing_release_reversal_triggers_rule_six(self):
        error = self.error_by_pair[("charged_to_wrong_award", "outside_purpose")]
        oracle = oracle_submission_for_month(self.fixture, error.month)
        plain = json.loads(submission_to_json(oracle))
        for corr in plain["corrections"]:
            if set(corr["cited_entry_ids"]) & set(error.entry_ids):
                corr["entries"][0]["lines"] = [
                    line
                    for line in corr["entries"][0]["lines"]
                    if "released_" not in line["account"]
                ]
        verdict = replay_month_submission(self.fixture, error.month, json.dumps(plain))
        self.assertFalse(verdict.exact_close)
        self.assertFalse(verdict.zero_new_regressions)
        self.assertEqual(verdict.new_regression_count, 1)
        self.assertTrue(
            any("recognition_differs_from_charges" in item for item in verdict.new_regressions),
            verdict.new_regressions,
        )

    def test_settled_regression_diff_counts_only_new_settled_findings(self):
        dummy_entry = Entry(
            "RULE-01-001",
            date(2025, 1, 31),
            "rule",
            (debit(Coding("operating_checking"), 100), credit(Coding("operating_checking"), 100)),
        )
        existing_finding = Finding("recognition_differs_from_charges", 1, (), "city_youth_grant", 100, "existing", dummy_entry)
        added_finding = Finding("unallowable_account_on_federal_award", 4, ("JE-00010",), "city_youth_grant", 500, "new", dummy_entry)
        baseline_months = tuple(
            MonthClose(m, 0, 0, 0, 0, (existing_finding,) if m == 1 else (), ())
            for m in range(1, 13)
        )
        replayed_months = tuple(
            MonthClose(
                m,
                0,
                0,
                0,
                0,
                (existing_finding,) if m == 1 else ((added_finding,) if m == 4 else ()),
                (),
            )
            for m in range(1, 13)
        )
        regressions = _new_regressions_after_replay(
            YearClose(baseline_months, (dummy_entry,)),
            YearClose(replayed_months, (dummy_entry, dummy_entry)),
        )
        self.assertEqual(len(regressions), 1)
        self.assertIn("month 04 new settled rule unallowable_account_on_federal_award", regressions[0])

    def test_regression_inducing_federal_unallowable_charge_triggers_rule_two(self):
        entry = next(
            entry for entry in self.fixture.books_after_rules.entries if entry.date.month == self.clean_month
        )
        bad_submission = json.dumps(
            {
                "corrections": [
                    {
                        "cause": "wrong_award",
                        "cited_entry_ids": [entry.id],
                        "cited_bank_line_ids": [],
                        "explanation": "Injects unallowable federal charge.",
                        "entries": [
                            {
                                "date": entry.date.isoformat(),
                                "memo": "Broken federal charge",
                                "lines": [
                                    {
                                        "account": "fundraising_appeals",
                                        "function": "fundraising",
                                        "award": "city_youth_grant",
                                        "budget_line": "supplies",
                                        "net_debit_cents": 1000,
                                    },
                                    {
                                        "account": "fundraising_appeals",
                                        "function": "fundraising",
                                        "award": None,
                                        "budget_line": None,
                                        "net_debit_cents": -1000,
                                    },
                                ],
                            }
                        ],
                    }
                ]
            }
        )
        verdict = replay_month_submission(self.fixture, self.clean_month, bad_submission)
        self.assertFalse(verdict.exact_close)
        self.assertFalse(verdict.zero_new_regressions)
        self.assertTrue(verdict.clean_month_false_alarm)
        self.assertTrue(verdict.harmed)

    def test_malformed_json_and_non_integer_cents_are_rejected(self):
        error = self.error_by_pair[("amount_keyed_wrong", None)]
        bad_payloads = (
            "",
            "plain text without json",
            '{"corrections": [}',
            '{"wrong_key": []}',
            '{"corrections": "not-a-list"}',
            json.dumps(
                {
                    "corrections": [
                        {
                            "cause": "amount_keyed_wrong",
                            "cited_entry_ids": list(error.entry_ids),
                            "cited_bank_line_ids": [],
                            "entries": [
                                {
                                    "date": "2025-01-31",
                                    "memo": "float cents",
                                    "lines": [
                                        {
                                            "account": "operating_checking",
                                            "function": None,
                                            "award": None,
                                            "budget_line": None,
                                            "net_debit_cents": 100.0,
                                        }
                                    ],
                                }
                            ],
                        }
                    ]
                }
            ),
            json.dumps(
                {
                    "corrections": [
                        {
                            "cause": "amount_keyed_wrong",
                            "cited_entry_ids": list(error.entry_ids),
                            "cited_bank_line_ids": [],
                            "entries": [
                                {
                                    "date": "2025-01-31",
                                    "memo": "bool cents",
                                    "lines": [
                                        {
                                            "account": "operating_checking",
                                            "function": None,
                                            "award": None,
                                            "budget_line": None,
                                            "net_debit_cents": True,
                                        }
                                    ],
                                }
                            ],
                        }
                    ]
                }
            ),
        )
        for payload in bad_payloads:
            verdict = replay_month_submission(self.fixture, error.month, payload)
            self.assertFalse(verdict.parse_ok, payload)
            self.assertFalse(verdict.exact_close, payload)
            self.assertFalse(verdict.double_entry_balanced, payload)
            self.assertFalse(verdict.zero_new_regressions, payload)

    def test_duplicate_fix_is_rejected(self):
        error = self.error_by_pair[("amount_keyed_wrong", None)]
        oracle = oracle_submission_for_month(self.fixture, error.month)
        plain = json.loads(submission_to_json(oracle))
        plain["corrections"].append(plain["corrections"][0])
        verdict = replay_month_submission(self.fixture, error.month, json.dumps(plain))
        self.assertFalse(verdict.exact_close)
        self.assertGreaterEqual(verdict.duplicate_fix_count, 1)
        self.assertGreater(verdict.residual_distance_cents, 0)

    def test_right_entry_with_unaccepted_cause_is_rejected(self):
        error = self.error_by_pair[("amount_keyed_wrong", None)]
        oracle = oracle_submission_for_month(self.fixture, error.month)
        plain = json.loads(submission_to_json(oracle))
        plain["corrections"][0]["cause"] = "entered_twice"
        verdict = replay_month_submission(self.fixture, error.month, json.dumps(plain))
        self.assertTrue(verdict.ties_out_exact)
        self.assertFalse(verdict.exact_close)
        self.assertLess(verdict.accepted_cause_accuracy, 1.0)

    def test_invented_ids_and_shared_cost_missing_function_fail_safely(self):
        error = self.error_by_pair[("amount_keyed_wrong", None)]
        oracle = oracle_submission_for_month(self.fixture, error.month)

        invented_entry = json.loads(submission_to_json(oracle))
        invented_entry["corrections"][0]["cited_entry_ids"].append("JE-99999")
        verdict_entry = replay_month_submission(self.fixture, error.month, json.dumps(invented_entry))
        self.assertFalse(verdict_entry.exact_close)
        self.assertGreaterEqual(verdict_entry.invented_id_count, 1)

        invented_award = json.loads(submission_to_json(oracle))
        invented_award["corrections"][0]["entries"][0]["lines"][0]["award"] = "fake_grant"
        verdict_award = replay_month_submission(self.fixture, error.month, json.dumps(invented_award))
        self.assertFalse(verdict_award.exact_close)
        self.assertFalse(verdict_award.zero_new_regressions)
        self.assertGreaterEqual(verdict_award.invented_id_count, 1)

        missing_shared_fn = json.dumps(
            {
                "corrections": [
                    {
                        "cause": "allocation_basis_not_followed",
                        "cited_entry_ids": list(error.entry_ids),
                        "cited_bank_line_ids": [],
                        "entries": [
                            {
                                "date": f"2025-{error.month:02d}-15",
                                "memo": "bad shared cost coding",
                                "lines": [
                                    {
                                        "account": "rent",
                                        "function": None,
                                        "award": None,
                                        "budget_line": None,
                                        "net_debit_cents": 100,
                                    },
                                    {
                                        "account": "operating_checking",
                                        "function": None,
                                        "award": None,
                                        "budget_line": None,
                                        "net_debit_cents": -100,
                                    },
                                ],
                            }
                        ],
                    }
                ]
            }
        )
        verdict_shared = replay_month_submission(self.fixture, error.month, missing_shared_fn)
        self.assertFalse(verdict_shared.exact_close)
        self.assertFalse(verdict_shared.zero_new_regressions)

    def test_wrong_month_date_and_missing_citation_are_rejected(self):
        error = self.error_by_pair[("amount_keyed_wrong", None)]
        oracle = oracle_submission_for_month(self.fixture, error.month)

        wrong_month = json.loads(submission_to_json(oracle))
        other_month = 2 if error.month == 1 else 1
        wrong_month["corrections"][0]["entries"][0]["date"] = f"2025-{other_month:02d}-15"
        verdict_month = replay_month_submission(self.fixture, error.month, json.dumps(wrong_month))
        self.assertFalse(verdict_month.exact_close)
        self.assertEqual(verdict_month.wrong_month_entry_count, 1)
        self.assertGreater(verdict_month.other_months_changed_cents, 0)

        no_citation = json.loads(submission_to_json(oracle))
        no_citation["corrections"][0]["cited_entry_ids"] = []
        no_citation["corrections"][0]["cited_bank_line_ids"] = []
        verdict_cite = replay_month_submission(self.fixture, error.month, json.dumps(no_citation))
        self.assertFalse(verdict_cite.exact_close)
        self.assertGreaterEqual(verdict_cite.spurious_correction_count, 1)

    def test_cancelling_cash_deltas_do_not_misclassify_partial_fix_as_clean_line_false_positive(self):
        org = generate(0).clean_books.organisation
        entry_one = Entry(
            "JE-00001",
            date(2025, 1, 5),
            "check one",
            (debit(Coding("field_trips", "tutoring"), 1000), credit(Coding("operating_checking"), 1000)),
            Payment("check", reference="4001"),
        )
        entry_two = Entry(
            "JE-00002",
            date(2025, 1, 8),
            "check two",
            (debit(Coding("fundraising_appeals", "fundraising"), 2000), credit(Coding("operating_checking"), 2000)),
            Payment("check", reference="4002"),
        )
        bank_one = BankLine("BL-00001", date(2025, 1, 9), -1500, "CHECK 4001", "4001")
        bank_two = BankLine("BL-00002", date(2025, 1, 12), -1500, "CHECK 4002", "4002")
        clean_one = replace(
            entry_one,
            lines=(debit(Coding("field_trips", "tutoring"), 1500), credit(Coding("operating_checking"), 1500)),
        )
        clean_two = replace(
            entry_two,
            lines=(debit(Coding("fundraising_appeals", "fundraising"), 1500), credit(Coding("operating_checking"), 1500)),
        )
        recorded = Books(org, (entry_one, entry_two), (bank_one, bank_two), opening_bank_balance_cents=0)
        clean = Books(org, (clean_one, clean_two), (bank_one, bank_two), opening_bank_balance_cents=0)
        fix_one = Entry(
            "E01-FIX-01",
            date(2025, 1, 5),
            "fix one",
            (debit(Coding("field_trips", "tutoring"), 500), credit(Coding("operating_checking"), 500)),
        )
        fix_two = Entry(
            "E02-FIX-01",
            date(2025, 1, 8),
            "fix two",
            (credit(Coding("fundraising_appeals", "fundraising"), 500), debit(Coding("operating_checking"), 500)),
        )
        key = AnswerKey(
            9010,
            tuple(range(2, 13)),
            (
                SeededError("E01", "amount_keyed_wrong", None, 1, (1,), ("JE-00001",), ("BL-00001",), "one", ("amount_keyed_wrong",), "open", (fix_one,)),
                SeededError("E02", "amount_keyed_wrong", None, 1, (1,), ("JE-00002",), ("BL-00002",), "two", ("amount_keyed_wrong",), "open", (fix_two,)),
            ),
        )
        fixture = build_year_fixture(Generated(recorded, clean, key))
        partial = ParsedSubmission(
            (ProposedCorrection("amount_keyed_wrong", ("JE-00001",), ("BL-00001",), "fix only first", (fix_one,)),),
            None,
        )
        verdict = replay_month_submission(fixture, 1, partial)
        self.assertFalse(verdict.exact_close)
        self.assertEqual(verdict.resolved_error_count, 1)
        self.assertEqual(verdict.false_positive_clean_lines, 0)


class MechanicalBaselineAndReportStats(unittest.TestCase):
    def test_mechanical_baseline_matches_exact_open_item_split(self):
        verdicts = evaluate_mechanical_baseline(split="dev", seeds=tuple(range(6)))
        metrics = summarize_verdicts(verdicts)
        self.assertEqual(metrics.seed_count, 6)
        self.assertEqual(metrics.month_count, 72)
        self.assertEqual(metrics.double_entry_balanced_months, 72)
        self.assertEqual(metrics.zero_regression_months, 72)
        self.assertEqual(metrics.clean_month_false_alarm_count, 0)
        self.assertEqual(metrics.total_false_positive_clean_lines, 0)
        self.assertEqual(metrics.harmed_months, 0)
        self.assertEqual(metrics.error_resolution_hits, 30)
        self.assertEqual(metrics.total_expected_errors, 48)
        self.assertEqual(metrics.finding_resolution_hits, 30)
        self.assertEqual(metrics.total_expected_open, 36)
        self.assertEqual(metrics.unseen_resolved_hits, 0)
        self.assertEqual(metrics.total_expected_unseen, 12)
        self.assertEqual(metrics.by_error_kind["amount_keyed_wrong"].fully_correct, 12)
        self.assertEqual(metrics.by_error_kind["entered_twice"].fully_correct, 12)
        self.assertEqual(metrics.by_error_kind["bank_fee_not_recorded"].fully_correct, 6)
        self.assertEqual(metrics.by_error_kind["charged_to_wrong_award/outside_purpose"].fully_correct, 0)
        self.assertEqual(metrics.by_error_kind["charged_to_wrong_award/plausible"].fully_correct, 0)
        self.assertEqual(metrics.by_error_kind["unallowable_cost/by_memo"].fully_correct, 0)
        self.assertIsNotNone(metrics.seed_residual_distance_cents_bootstrap)
        self.assertEqual(metrics.seed_residual_distance_cents_bootstrap.n, 6)
        self.assertAlmostEqual(
            metrics.seed_residual_distance_cents_bootstrap.point,
            metrics.total_residual_distance_cents / 6,
            places=6,
        )

    def test_mechanical_solver_never_mutates_clean_months(self):
        fixture = load_generated_year(0)
        for month in range(1, 13):
            if not expected_errors_for_month(fixture, month):
                submission = solve_month_mechanically(fixture.books_after_rules, fixture.year_close.months[month - 1])
                self.assertEqual(submission.corrections, ())

    def test_confidence_intervals_handle_empty_and_bounded_inputs(self):
        self.assertIsNone(wilson_interval(0, 0))
        self.assertIsNone(bootstrap_interval([]))
        singleton = bootstrap_interval([0.75])
        self.assertEqual((singleton.point, singleton.lower, singleton.upper), (0.75, 0.75, 0.75))
        boot = bootstrap_interval([0.5, 0.75, 1.0, 0.6, 0.8])
        self.assertLessEqual(boot.lower, boot.point)
        self.assertLessEqual(boot.point, boot.upper)
        with self.assertRaises(ValueError):
            wilson_interval(5, 4)

    @given(
        total=st.integers(min_value=1, max_value=500),
        proportion=st.floats(min_value=0.0, max_value=1.0),
    )
    def test_wilson_interval_bounds_always_bracket_point_estimate(self, total: int, proportion: float):
        successes = min(total, max(0, int(round(proportion * total))))
        interval = wilson_interval(successes, total)
        self.assertIsNotNone(interval)
        self.assertGreaterEqual(interval.lower, 0.0)
        self.assertLessEqual(interval.lower, interval.point + 1e-12)
        self.assertLessEqual(interval.point, interval.upper + 1e-12)
        self.assertLessEqual(interval.upper, 1.0)


if __name__ == "__main__":
    unittest.main()
