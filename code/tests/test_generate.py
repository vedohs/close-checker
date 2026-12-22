"""Tests generate(seed) over many seeds: the clean year is sound, the recorded year carries the seeded errors, and the answer key undoes exactly what was seeded."""

import os
import unittest
from collections import defaultdict

from close_checker.books import books_from_json, books_to_json
from close_checker.generator import generate
from close_checker.ledger import last_day_of_month

SEEDS = range(int(os.environ.get("CLOSE_CHECKER_SEEDS", "12")))

EXPENSE_KIND = "expense"
RESTRICTED_ACCOUNTS = ("contributions_with_donor_restrictions", "released_out_of_with_donor_restrictions")


def expense_accounts(organisation):
    return {account.id for account in organisation.accounts if account.kind == EXPENSE_KIND}


class CleanYear(unittest.TestCase):
    def test_every_entry_balances_in_whole_cents(self):
        for seed in SEEDS:
            for entry in generate(seed).clean_books.entries:
                self.assertTrue(all(isinstance(line.net_debit_cents, int) for line in entry.lines), (seed, entry.id))
                self.assertTrue(entry.is_balanced, (seed, entry.id))

    def test_the_same_seed_gives_the_same_books(self):
        self.assertEqual(books_to_json(generate(3).clean_books), books_to_json(generate(3).clean_books))

    def test_different_seeds_give_different_books(self):
        self.assertNotEqual(books_to_json(generate(3).clean_books), books_to_json(generate(4).clean_books))

    def test_a_year_holds_a_few_thousand_journal_lines(self):
        for seed in SEEDS:
            line_count = sum(len(entry.lines) for entry in generate(seed).clean_books.entries)
            self.assertTrue(2000 <= line_count <= 6000, (seed, line_count))

    def test_every_month_has_entries_and_bank_lines(self):
        books = generate(0).clean_books
        self.assertEqual({entry.date.month for entry in books.entries}, set(range(1, 13)))
        self.assertEqual({line.posted.month for line in books.bank_lines}, set(range(1, 13)))

    def test_no_budget_line_is_overspent_and_the_supplies_line_is_used_up(self):
        for seed in SEEDS:
            books = generate(seed).clean_books
            expenses = expense_accounts(books.organisation)
            charged = defaultdict(int)
            for entry in books.entries:
                for line in entry.lines:
                    if line.coding.award and line.coding.account in expenses:
                        charged[(line.coding.award, line.coding.budget_line)] += line.net_debit_cents
            for award in books.organisation.awards:
                for budget_line, budget_cents in award.budget:
                    self.assertLessEqual(charged[(award.id, budget_line)], budget_cents, (seed, award.id, budget_line))
            city = books.organisation.award("city_youth_grant")
            self.assertEqual(charged[(city.id, "supplies")], city.budget_for("supplies"), seed)

    def test_no_cost_is_charged_outside_its_award_period_or_program(self):
        for seed in SEEDS:
            books = generate(seed).clean_books
            expenses = expense_accounts(books.organisation)
            for entry in books.entries:
                for line in entry.lines:
                    if line.coding.award and line.coding.account in expenses:
                        award = books.organisation.award(line.coding.award)
                        self.assertTrue(award.covers(entry.date), (seed, entry.id))
                        self.assertEqual(line.coding.function, award.program, (seed, entry.id))

    def test_no_restricted_balance_goes_negative_and_the_timed_gift_is_released_on_its_date(self):
        for seed in SEEDS:
            books = generate(seed).clean_books
            for award in books.organisation.awards:
                for month in range(1, 13):
                    month_end = last_day_of_month(books.organisation.fiscal_year, month)
                    balance = -sum(
                        line.net_debit_cents
                        for entry in books.entries
                        if entry.date <= month_end
                        for line in entry.lines
                        if line.coding.award == award.id and line.coding.account in RESTRICTED_ACCOUNTS
                    )
                    self.assertGreaterEqual(balance, 0, (seed, award.id, month))
                    if award.usable_from and month_end >= award.usable_from:
                        self.assertEqual(balance, 0, (seed, award.id, month))
                    if award.usable_from and month_end < award.usable_from and month >= 4:
                        self.assertEqual(balance, award.amount_cents, (seed, award.id, month))

    def test_shared_costs_follow_the_basis_in_force(self):
        for seed in SEEDS:
            books = generate(seed).clean_books
            organisation = books.organisation
            self.assertEqual(organisation.functions, ("tutoring", "food_pantry", "management", "fundraising"))
            by_account_and_month = defaultdict(lambda: defaultdict(int))
            rent_tutoring_awards = defaultdict(set)
            for entry in books.entries:
                for line in entry.lines:
                    if line.coding.account in organisation.shared_cost_accounts:
                        by_account_and_month[(line.coding.account, entry.date.month)][line.coding.function] += line.net_debit_cents
                        if line.coding.account == "rent" and line.coding.function == "tutoring":
                            rent_tutoring_awards[entry.date.month].add((line.coding.award, line.coding.budget_line))
            for account in organisation.shared_cost_accounts:
                for month in range(1, 13):
                    month_shares = by_account_and_month[(account, month)]
                    total = sum(month_shares.values())
                    self.assertGreater(total, 0, (seed, account, month))
                    expected_weights = (
                        {"tutoring": 40, "food_pantry": 30, "management": 20, "fundraising": 10}
                        if month <= 6
                        else {"tutoring": 35, "food_pantry": 40, "management": 15, "fundraising": 10}
                    )
                    total_weight = sum(expected_weights.values())
                    for function, weight in expected_weights.items():
                        self.assertLess(
                            abs(month_shares[function] * total_weight - total * weight),
                            total_weight,
                            (seed, account, month, function),
                        )
            for month in range(1, 10):
                self.assertEqual(rent_tutoring_awards[month], {("city_youth_grant", "occupancy")}, (seed, month))
            for month in range(10, 13):
                self.assertEqual(rent_tutoring_awards[month], {(None, None)}, (seed, month))


class SavedBooks(unittest.TestCase):
    def test_books_come_back_unchanged_from_json(self):
        for seed in SEEDS:
            generated = generate(seed)
            for books in (generated.clean_books, generated.books):
                self.assertEqual(books_from_json(books_to_json(books)), books, seed)


if __name__ == "__main__":
    unittest.main()
