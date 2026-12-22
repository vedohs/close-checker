"""Tests deterministic seed splits, strict zero answer-key leakage, and boundary-stress fixtures for close_checker_eval.dataset."""

from __future__ import annotations

import json
import unittest
from datetime import date

from close_checker.answer_key import AnswerKey, SeededError
from close_checker.books import BankLine, Books
from close_checker.generator import Generated, generate
from close_checker.ledger import Coding, Entry, Line, Payment, credit, debit
from close_checker_eval.dataset import (
    DEV_SEEDS,
    HELD_OUT_SEEDS,
    SEALED_RESERVE_SEEDS,
    SYSTEM_PROMPT,
    YearFixture,
    build_dataset,
    build_month_payload,
    build_month_sample,
    build_year_fixture,
    load_generated_year,
    seeds_for_split,
)

FORBIDDEN_METADATA_KEYS = {
    "answer_key",
    "clean_books",
    "clean_months",
    "expected_errors",
    "is_clean_month",
    "rules_outcome",
    "unseen_error_count",
    "what_happened",
}
ALLOWED_METADATA_KEYS = {
    "seed",
    "split",
    "month",
    "fiscal_year",
    "open_item_count",
    "rules_settled_count",
}


class SeedSplits(unittest.TestCase):
    def test_dev_held_out_and_reserve_splits_are_disjoint_and_non_empty(self):
        self.assertEqual(len(DEV_SEEDS), 20)
        self.assertEqual(len(HELD_OUT_SEEDS), 20)
        self.assertEqual(len(SEALED_RESERVE_SEEDS), 20)
        self.assertFalse(set(DEV_SEEDS) & set(HELD_OUT_SEEDS))
        self.assertFalse(set(DEV_SEEDS) & set(SEALED_RESERVE_SEEDS))
        self.assertFalse(set(HELD_OUT_SEEDS) & set(SEALED_RESERVE_SEEDS))

    def test_seeds_for_split_slices_and_rejects_invalid_inputs(self):
        self.assertEqual(seeds_for_split("dev", 3), (0, 1, 2))
        self.assertEqual(seeds_for_split("held_out", 2), (1000, 1001))
        self.assertEqual(seeds_for_split("sealed_reserve", 2), (2000, 2001))
        with self.assertRaises(ValueError):
            seeds_for_split("unknown")
        with self.assertRaises(ValueError):
            seeds_for_split("dev", 99)
        with self.assertRaises(ValueError):
            seeds_for_split("dev", -1)

    def test_dataset_generation_is_deterministic_for_identical_seeds(self):
        first = build_dataset("dev", seeds=(0, 1), months=(1, 4, 8))
        second = build_dataset("dev", seeds=(0, 1), months=(1, 4, 8))
        self.assertEqual(len(first), 6)
        for sample_a, sample_b in zip(first, second):
            self.assertEqual(sample_a.id, sample_b.id)
            self.assertEqual(sample_a.input, sample_b.input)
            self.assertEqual(sample_a.target, sample_b.target)
            self.assertEqual(sample_a.metadata, sample_b.metadata)


class ZeroLeakageFirewall(unittest.TestCase):
    def test_no_answer_key_or_clean_books_fields_leak_into_samples(self):
        for seed in (0, 1, 2):
            fixture = load_generated_year(seed)
            dataset = build_dataset("dev", seeds=(seed,))
            self.assertEqual(len(dataset), 12)
            key = fixture.generated.answer_key
            secret_markers = [
                "answer_key",
                "clean_books",
                "clean_months",
                "rules_outcome",
                "what_happened",
                "accepted_causes",
            ]
            for error in key.errors:
                secret_markers.append(error.what_happened)
                for corr in error.correction:
                    secret_markers.append(corr.id)

            for sample in dataset:
                self.assertEqual(set(sample.metadata.keys()), ALLOWED_METADATA_KEYS)
                self.assertFalse(set(sample.metadata.keys()) & FORBIDDEN_METADATA_KEYS)
                sample_blob = json.dumps(
                    {
                        "id": sample.id,
                        "input": sample.input,
                        "target": sample.target,
                        "metadata": sample.metadata,
                    }
                )
                for marker in secret_markers:
                    self.assertNotIn(marker, sample_blob, (seed, sample.id, marker))
                for error in key.errors:
                    self.assertNotIn(f'"{error.id}"', sample_blob, (seed, sample.id, error.id))

    def test_unseen_error_month_exposes_recorded_entry_and_hides_clean_reclassification(self):
        fixture = load_generated_year(0)
        unseen = next(
            error for error in fixture.generated.answer_key.errors if error.rules_outcome == "unseen"
        )
        sample = build_month_sample(fixture, seed=0, month=unseen.month, split="dev")
        payload = json.loads(str(sample.input))
        journal_by_id = {entry["id"]: entry for entry in payload["journal_entries"]}
        recorded_entry = journal_by_id[unseen.entry_ids[0]]
        expected_recorded = next(
            entry for entry in fixture.books_after_rules.entries if entry.id == unseen.entry_ids[0]
        )
        self.assertEqual(
            [line["award"] for line in recorded_entry["lines"]],
            [line.coding.award for line in expected_recorded.lines],
        )
        self.assertNotIn("answer_key", SYSTEM_PROMPT)
        self.assertNotIn("clean_books", SYSTEM_PROMPT)


class BoundaryStressFixtures(unittest.TestCase):
    def _standing_facts(self):
        return generate(0).clean_books.organisation

    def test_empty_month_fixture_builds_cleanly(self):
        org = self._standing_facts()
        empty_books = Books(org, (), (), opening_bank_balance_cents=0)
        generated = Generated(empty_books, empty_books, AnswerKey(9001, tuple(range(1, 13)), ()))
        fixture = build_year_fixture(generated)
        dataset = build_dataset("dev", seeds=(9001,), months=(1,), case_loader=lambda _: fixture)
        sample = dataset[0]
        payload = json.loads(str(sample.input))
        self.assertEqual(payload["journal_entries"], [])
        self.assertEqual(payload["bank_lines"], [])
        self.assertEqual(payload["rules_open_findings"], [])
        self.assertEqual(sample.metadata["open_item_count"], 0)

    def test_singular_bank_fee_fixture_surfaces_single_open_item(self):
        org = self._standing_facts()
        fee_line = BankLine("BL-00001", date(2025, 1, 31), -2500, "MONTHLY SERVICE FEE")
        recorded = Books(org, (), (fee_line,), opening_bank_balance_cents=0)
        fee_entry = Entry(
            "JE-00001",
            date(2025, 1, 31),
            "Bank service fee Jan",
            (debit(Coding("bank_and_processing_fees", "management"), 2500), credit(Coding("operating_checking"), 2500)),
            Payment("bank_charge"),
        )
        clean = Books(org, (fee_entry,), (fee_line,), opening_bank_balance_cents=0)
        error = SeededError(
            id="E01",
            kind="bank_fee_not_recorded",
            variant=None,
            month=1,
            months_affected=(1,),
            entry_ids=(),
            bank_line_ids=("BL-00001",),
            what_happened="Unrecorded fee.",
            accepted_causes=("not_recorded",),
            rules_outcome="open",
            correction=(fee_entry,),
        )
        fixture = build_year_fixture(Generated(recorded, clean, AnswerKey(9002, tuple(range(2, 13)), (error,))))
        sample = build_month_sample(fixture, seed=9002, month=1, split="dev")
        payload = json.loads(str(sample.input))
        self.assertEqual(len(payload["bank_lines"]), 1)
        self.assertEqual(len(payload["rules_open_findings"]), 1)
        self.assertEqual(payload["rules_open_findings"][0]["kind"], "bank_line_without_entry")

    def test_cross_month_open_item_includes_earlier_referenced_entry(self):
        org = self._standing_facts()
        jan_check = Entry(
            "JE-00001",
            date(2025, 1, 29),
            "Late January check",
            (debit(Coding("field_trips", "tutoring"), 12700), credit(Coding("operating_checking"), 12700)),
            Payment("check", reference="3001"),
        )
        feb_bank = BankLine("BL-00001", date(2025, 2, 3), -17200, "CHECK 3001", "3001")
        books = Books(org, (jan_check,), (feb_bank,), opening_bank_balance_cents=0)
        fixture = build_year_fixture(Generated(books, books, AnswerKey(9003, (), ())))
        feb_close = fixture.year_close.months[1]
        payload = build_month_payload(fixture.books_after_rules, feb_close)
        entry_ids = [entry["id"] for entry in payload["journal_entries"]]
        self.assertIn("JE-00001", entry_ids)

    def test_invalid_month_index_is_refused(self):
        fixture: YearFixture = load_generated_year(0)
        for bad_month in (0, 13, -1):
            with self.assertRaises(ValueError):
                build_month_sample(fixture, seed=0, month=bad_month, split="dev")


if __name__ == "__main__":
    unittest.main()
