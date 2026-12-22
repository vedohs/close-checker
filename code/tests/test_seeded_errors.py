"""Tests the recorded year and its answer key over many seeds: each kind of error is really in the books as described, and posting the key's corrections gives back the clean books."""

import os
import unittest
from collections import defaultdict

from close_checker.answer_key import answer_key_from_json, answer_key_to_json
from close_checker.books import books_to_json
from close_checker.generator import generate
from close_checker.ledger import activity_by_month, same_activity

SEEDS = range(int(os.environ.get("CLOSE_CHECKER_SEEDS", "12")))

EVERY_KIND_AND_VARIANT = {
    ("amount_keyed_wrong", None),
    ("entered_twice", None),
    ("bank_fee_not_recorded", None),
    ("charged_to_wrong_award", "outside_purpose"),
    ("charged_to_wrong_award", "plausible"),
    ("unallowable_cost", "by_account"),
    ("unallowable_cost", "by_memo"),
    ("released_before_time_restriction", None),
    ("budget_line_overspent", None),
    ("charged_outside_award_period", None),
    ("stale_allocation_basis", None),
}
CITY, BRAMBLE_BROOK = "city_youth_grant", "bramble_brook_foundation_grant"


class Recorded:
    def __init__(self, seed):
        self.generated = generate(seed)
        self.books = self.generated.books
        self.key = self.generated.answer_key
        self.entry_by_id = {entry.id: entry for entry in self.books.entries}
        self.bank_line_by_id = {line.id: line for line in self.books.bank_lines}

    def errors_of(self, kind, variant=None):
        return [error for error in self.key.errors if (error.kind, error.variant) == (kind, variant)]

    def entries_of(self, error):
        return [self.entry_by_id[entry_id] for entry_id in error.entry_ids]


class RecordedYear(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.years = [Recorded(seed) for seed in SEEDS]

    def test_every_recorded_entry_and_every_correction_balances(self):
        for year in self.years:
            for entry in year.books.entries:
                self.assertTrue(entry.is_balanced, (year.key.seed, entry.id))
            for error in year.key.errors:
                self.assertTrue(error.correction, (year.key.seed, error.id))
                for entry in error.correction:
                    self.assertTrue(entry.is_balanced, (year.key.seed, error.id))

    def test_every_kind_of_error_is_seeded(self):
        for year in self.years:
            self.assertEqual({(error.kind, error.variant) for error in year.key.errors}, EVERY_KIND_AND_VARIANT, year.key.seed)

    def test_the_bank_feed_is_the_same_whatever_the_books_say(self):
        for year in self.years:
            self.assertEqual(year.books.bank_lines, year.generated.clean_books.bank_lines)

    def test_posting_every_correction_gives_back_the_clean_books(self):
        for year in self.years:
            corrections = [entry for error in year.key.errors for entry in error.correction]
            self.assertTrue(same_activity([*year.books.entries, *corrections], year.generated.clean_books.entries), year.key.seed)

    def test_the_books_differ_from_clean_only_in_months_the_key_names(self):
        for year in self.years:
            recorded, clean = activity_by_month(year.books.entries), activity_by_month(year.generated.clean_books.entries)
            months_that_differ = {month for (month, coding) in set(recorded) | set(clean) if recorded.get((month, coding), 0) != clean.get((month, coding), 0)}
            months_named = {month for error in year.key.errors for month in error.months_affected}
            self.assertEqual(months_that_differ, months_named, year.key.seed)

    def test_at_least_three_months_are_clean(self):
        for year in self.years:
            self.assertGreaterEqual(len(year.key.clean_months), 3, year.key.seed)
            months_named = {month for error in year.key.errors for month in error.months_affected}
            self.assertEqual(year.key.clean_months, tuple(sorted(set(range(1, 13)) - months_named)), year.key.seed)

    def test_the_key_points_at_entries_and_bank_lines_that_exist(self):
        for year in self.years:
            for error in year.key.errors:
                self.assertTrue(error.entry_ids or error.bank_line_ids, (year.key.seed, error.id))
                self.assertTrue(set(error.entry_ids) <= set(year.entry_by_id), (year.key.seed, error.id))
                self.assertTrue(set(error.bank_line_ids) <= set(year.bank_line_by_id), (year.key.seed, error.id))
                self.assertTrue(error.accepted_causes, (year.key.seed, error.id))
                self.assertIn(error.rules_outcome, ("settled", "open", "unseen"))

    def test_the_same_seed_gives_the_same_recorded_books_and_key(self):
        again = generate(SEEDS[0])
        self.assertEqual(books_to_json(again.books), books_to_json(self.years[0].books))
        self.assertEqual(answer_key_to_json(again.answer_key), answer_key_to_json(self.years[0].key))

    def test_the_key_comes_back_unchanged_from_json(self):
        for year in self.years:
            self.assertEqual(answer_key_from_json(answer_key_to_json(year.key)), year.key, year.key.seed)

    def test_leaving_errors_out_leaves_their_months_clean(self):
        year = self.years[0]
        one_error = year.key.errors[0]
        alone = generate(year.key.seed, only_errors=[one_error.id])
        self.assertEqual([error.id for error in alone.answer_key.errors], [one_error.id])
        self.assertEqual(
            alone.answer_key.clean_months,
            tuple(sorted(set(range(1, 13)) - set(one_error.months_affected))),
        )
        self.assertTrue(same_activity([*alone.books.entries, *one_error.correction], alone.clean_books.entries))
        no_errors = generate(year.key.seed, only_errors=[])
        self.assertEqual(no_errors.answer_key.clean_months, tuple(range(1, 13)))
        self.assertEqual(no_errors.answer_key.errors, ())


class EachKindAsRecorded(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.years = [Recorded(seed) for seed in SEEDS]

    def test_an_amount_keyed_wrong_differs_from_the_bank_by_swapped_digits(self):
        for year in self.years:
            for error in year.errors_of("amount_keyed_wrong"):
                (entry,), (bank_line_id,) = year.entries_of(error), error.bank_line_ids
                recorded = entry.net_debit_cents_on("operating_checking")
                at_bank = year.bank_line_by_id[bank_line_id].net_deposit_cents
                self.assertNotEqual(recorded, at_bank)
                self.assertEqual((recorded - at_bank) % 9, 0)
                self.assertEqual(sorted(str(abs(recorded))), sorted(str(abs(at_bank))))

    def test_an_entry_entered_twice_appears_twice_with_one_bank_line(self):
        for year in self.years:
            for error in year.errors_of("entered_twice"):
                first, second = year.entries_of(error)
                self.assertEqual(first.lines, second.lines)
                self.assertNotEqual(first.id, second.id)

    def test_an_unrecorded_bank_fee_has_a_bank_line_and_no_entry(self):
        for year in self.years:
            (error,) = year.errors_of("bank_fee_not_recorded")
            (bank_line_id,) = error.bank_line_ids
            fee = year.bank_line_by_id[bank_line_id]
            self.assertEqual(fee.description, "MONTHLY SERVICE FEE")
            fee_entries_that_month = [
                entry for entry in year.books.entries
                if entry.payment and entry.payment.method == "bank_charge" and entry.date.month == fee.posted.month
            ]
            self.assertEqual(fee_entries_that_month, [])

    def test_a_cost_outside_the_award_purpose_keeps_its_own_function(self):
        for year in self.years:
            (error,) = year.errors_of("charged_to_wrong_award", "outside_purpose")
            (entry,) = year.entries_of(error)
            self.assertTrue(any(line.coding.award == BRAMBLE_BROOK and line.coding.function == "tutoring" for line in entry.lines))

    def test_a_plausible_wrong_award_is_coded_like_a_pantry_cost_but_its_memo_says_fundraising(self):
        for year in self.years:
            (error,) = year.errors_of("charged_to_wrong_award", "plausible")
            (entry,) = year.entries_of(error)
            self.assertTrue(any(line.coding == _coding("food_purchases", "food_pantry", BRAMBLE_BROOK) for line in entry.lines))
            self.assertTrue("Donor" in entry.memo or "gala" in entry.memo, entry.memo)

    def test_an_unallowable_account_is_charged_to_the_federal_award(self):
        for year in self.years:
            (error,) = year.errors_of("unallowable_cost", "by_account")
            (entry,) = year.entries_of(error)
            self.assertTrue(any(line.coding.account == "fundraising_appeals" and line.coding.award == CITY for line in entry.lines))

    def test_an_unallowable_memo_names_alcohol_on_an_allowed_account(self):
        for year in self.years:
            (error,) = year.errors_of("unallowable_cost", "by_memo")
            (entry,) = year.entries_of(error)
            self.assertTrue(any(line.coding.account == "meals_and_events" and line.coding.award == CITY for line in entry.lines))
            self.assertTrue("wine" in entry.memo or "beer" in entry.memo, entry.memo)

    def test_an_early_release_is_dated_before_the_gift_may_be_used(self):
        for year in self.years:
            (error,) = year.errors_of("released_before_time_restriction")
            (entry,) = year.entries_of(error)
            gift = year.books.organisation.award("alder_family_gift")
            self.assertLess(entry.date, gift.usable_from)
            self.assertIn(7, error.months_affected)

    def test_an_overspent_line_is_charged_past_its_budget(self):
        for year in self.years:
            (error,) = year.errors_of("budget_line_overspent")
            city = year.books.organisation.award(CITY)
            charged = sum(
                line.net_debit_cents for entry in year.books.entries if entry.date <= city.ends for line in entry.lines
                if line.coding.award == CITY and line.coding.budget_line == "supplies" and line.coding.account == "program_supplies"
            )
            self.assertGreater(charged, city.budget_for("supplies"), year.key.seed)

    def test_a_cost_outside_the_period_is_dated_after_the_award_ends(self):
        for year in self.years:
            (error,) = year.errors_of("charged_outside_award_period")
            (entry,) = year.entries_of(error)
            self.assertGreater(entry.date, year.books.organisation.award(CITY).ends)
            self.assertTrue(any(line.coding.award == CITY for line in entry.lines))

    def test_a_stale_basis_keeps_the_former_shares_for_more_than_one_month(self):
        for year in self.years:
            (error,) = year.errors_of("stale_allocation_basis")
            self.assertGreaterEqual(len(error.months_affected), 2)
            rent_by_function = defaultdict(int)
            for entry in year.entries_of(error):
                if entry.date.month == 7:
                    for line in entry.lines:
                        if line.coding.account == "rent":
                            rent_by_function[line.coding.function] += line.net_debit_cents
            self.assertEqual(rent_by_function["tutoring"] * 100, sum(rent_by_function.values()) * 40)


def _coding(account, function, award):
    from close_checker.ledger import Coding
    return Coding(account, function, award)


if __name__ == "__main__":
    unittest.main()
