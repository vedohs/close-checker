"""Tests close_year(books): hand-built books with known outcomes across all nine rules and bank-matching edge cases, then generated years where clean, repaired and recorded books obey every close invariant."""

import os
import unittest
from dataclasses import replace
from datetime import date

from close_checker.award_accounting import charged_cents, recognition_lines, release_lines
from close_checker.books import BankLine, Books
from close_checker.close import books_after_rules, close_year
from close_checker.generator import generate
from close_checker.ledger import Coding, Entry, Line, Payment, credit, debit, last_day_of_month, same_activity

SEEDS = range(int(os.environ.get("CLOSE_CHECKER_SEEDS", "12")))

CASH = Coding("operating_checking")
GIFTS = Coding("contributions_without_donor_restrictions")
OFFICE_COSTS = Coding("professional_fees", "management")
CITY, BRAMBLE_BROOK, ALDER = "city_youth_grant", "bramble_brook_foundation_grant", "alder_family_gift"
STANDING_FACTS = generate(0).clean_books.organisation


def paid(entry_id, on, cents, method, reference=None, batch=None):
    return Entry(entry_id, on, "hand-built payment", (debit(OFFICE_COSTS, cents), credit(CASH, cents)), Payment(method, reference, batch))


def received(entry_id, on, cents, batch):
    return Entry(entry_id, on, "hand-built gift", (debit(CASH, cents), credit(GIFTS, cents)), Payment("deposit", None, batch))


def books_of(entries, bank_lines):
    return Books(STANDING_FACTS, tuple(entries), tuple(bank_lines), opening_bank_balance_cents=0)


def grants_receivable_balance(entries, through):
    return sum(
        line.net_debit_cents
        for entry in entries
        if entry.date <= through
        for line in entry.lines
        if line.coding.account == "grants_receivable"
    )


class BankMatchingByHand(unittest.TestCase):
    def test_a_check_clears_by_its_number_and_a_deposit_by_the_sum_of_its_gifts(self):
        books = books_of(
            [
                paid("A", date(2025, 1, 5), 10000, "check", reference="2001"),
                received("B", date(2025, 1, 6), 5000, "DEP-A"),
                received("C", date(2025, 1, 6), 2500, "DEP-A"),
            ],
            [
                BankLine("BL-1", date(2025, 1, 7), 7500, "DEPOSIT"),
                BankLine("BL-2", date(2025, 1, 9), -10000, "CHECK 2001", "2001"),
            ],
        )
        january = close_year(books).months[0]
        self.assertEqual(january.bank_lines_cleared, 2)
        self.assertEqual(january.open_items, ())
        self.assertEqual(january.outstanding_cents, 0)
        self.assertEqual(january.book_cash_cents, -2500)
        self.assertEqual(january.bank_cents, -2500)

    def test_a_bank_line_with_no_entry_is_listed_as_open(self):
        books = books_of([], [BankLine("BL-1", date(2025, 1, 31), -2500, "MONTHLY SERVICE FEE")])
        (item,) = close_year(books).months[0].open_items
        self.assertEqual((item.kind, item.cents, item.bank_line_ids, item.entry_ids), ("bank_line_without_entry", -2500, ("BL-1",), ()))

    def test_a_check_entered_for_another_amount_is_listed_as_open_with_the_difference(self):
        books = books_of(
            [paid("A", date(2025, 1, 5), 12700, "check", reference="2001")],
            [BankLine("BL-1", date(2025, 1, 9), -17200, "CHECK 2001", "2001")],
        )
        (item,) = close_year(books).months[0].open_items
        self.assertEqual((item.kind, item.cents, item.bank_line_ids, item.entry_ids), ("amount_differs_from_bank", -4500, ("BL-1",), ("A",)))

    def test_a_card_payment_that_never_reaches_the_bank_goes_stale_and_a_recent_check_is_only_outstanding(self):
        books = books_of(
            [
                paid("A", date(2025, 1, 10), 4000, "card"),
                paid("B", date(2025, 1, 28), 9000, "check", reference="2002"),
            ],
            [],
        )
        january = close_year(books).months[0]
        (item,) = january.open_items
        self.assertEqual((item.kind, item.cents, item.entry_ids), ("entry_never_reached_bank", -4000, ("A",)))
        self.assertEqual(january.outstanding_cents, -9000)

    def test_a_payment_at_month_end_is_outstanding_and_then_clears(self):
        books = books_of(
            [paid("A", date(2025, 1, 30), 4000, "card")],
            [BankLine("BL-1", date(2025, 2, 1), -4000, "DEBIT CARD SOMEWHERE")],
        )
        january, february = close_year(books).months[:2]
        self.assertEqual((january.outstanding_cents, january.open_items, january.bank_lines_cleared), (-4000, (), 0))
        self.assertEqual((february.outstanding_cents, february.open_items, february.bank_lines_cleared), (0, (), 1))

    def test_an_open_item_is_listed_once_not_every_month(self):
        books = books_of([], [BankLine("BL-1", date(2025, 1, 31), -2500, "MONTHLY SERVICE FEE")])
        months = close_year(books).months
        self.assertEqual([len(month.open_items) for month in months], [1] + [0] * 11)

    def test_duplicate_check_references_do_not_overwrite_each_other(self):
        one_bank_line = books_of(
            [
                paid("C1", date(2025, 1, 5), 10000, "check", reference="5001"),
                paid("C2", date(2025, 1, 6), 10000, "check", reference="5001"),
            ],
            [BankLine("BL-1", date(2025, 1, 9), -10000, "CHECK 5001", "5001")],
        )
        months = close_year(one_bank_line).months
        self.assertEqual((months[0].bank_lines_cleared, months[0].outstanding_cents, months[0].open_items), (1, -10000, ()))
        (stale,) = months[2].open_items
        self.assertEqual((stale.kind, stale.entry_ids, stale.cents), ("entry_never_reached_bank", ("C2",), -10000))

        two_bank_lines = books_of(
            [
                paid("C1", date(2025, 1, 5), 10000, "check", reference="5001"),
                paid("C2", date(2025, 1, 6), 20000, "check", reference="5001"),
            ],
            [
                BankLine("BL-1", date(2025, 1, 9), -20000, "CHECK 5001", "5001"),
                BankLine("BL-2", date(2025, 1, 10), -10000, "CHECK 5001", "5001"),
            ],
        )
        january = close_year(two_bank_lines).months[0]
        self.assertEqual((january.bank_lines_cleared, january.outstanding_cents, january.open_items), (2, 0, ()))

    def test_cross_month_early_bank_line_is_not_double_handled(self):
        books = books_of(
            [paid("C1", date(2025, 2, 1), 10000, "check", reference="5001")],
            [BankLine("BL-1", date(2025, 1, 31), -10000, "CHECK 5001", "5001")],
        )
        january, february = close_year(books).months[:2]
        self.assertEqual(january.bank_lines_cleared, 0)
        self.assertEqual([item.kind for item in january.open_items], ["bank_line_without_entry"])
        self.assertEqual(february.bank_lines_cleared, 0)
        self.assertEqual(february.outstanding_cents, -10000)

    def test_month_end_cash_adjusting_entries_settle_all_three_bank_open_item_kinds(self):
        books = books_of(
            [
                paid("CHK", date(2025, 1, 5), 12700, "check", reference="2001"),
                paid("DUP-1", date(2025, 1, 10), 5000, "card"),
                paid("DUP-2", date(2025, 1, 12), 5000, "card"),
                Entry("AJE-CHK", date(2025, 1, 31), "fix keyed check", (debit(OFFICE_COSTS, 4500), credit(CASH, 4500))),
                Entry("AJE-DUP", date(2025, 1, 31), "reverse duplicate", (credit(OFFICE_COSTS, 5000), debit(CASH, 5000))),
                Entry(
                    "AJE-FEE", date(2025, 1, 31), "record bank fee",
                    (debit(Coding("bank_and_processing_fees", "management"), 2500), credit(CASH, 2500)),
                ),
            ],
            [
                BankLine("BL-1", date(2025, 1, 9), -17200, "CHECK 2001", "2001"),
                BankLine("BL-2", date(2025, 1, 11), -5000, "DEBIT CARD VENDOR"),
                BankLine("BL-3", date(2025, 1, 31), -2500, "MONTHLY SERVICE FEE"),
            ],
        )
        january = close_year(books).months[0]
        self.assertEqual(january.bank_lines_cleared, 3)
        self.assertEqual(january.open_items, ())
        self.assertEqual(january.outstanding_cents, 0)
        self.assertEqual(january.book_cash_cents, january.bank_cents)


class AwardRulesByHand(unittest.TestCase):
    def test_rule_1_resplits_stale_basis_and_nets_month_end_aje_cleanly(self):
        rent = Entry(
            "R1", date(2025, 7, 2), "July rent on stale basis",
            (
                debit(Coding("rent", "tutoring", CITY, "occupancy"), 4000),
                debit(Coding("rent", "food_pantry"), 3000),
                debit(Coding("rent", "management"), 2000),
                debit(Coding("rent", "fundraising"), 1000),
                credit(CASH, 10000),
            ),
            Payment("check", "6001"),
        )
        billing = Entry("B1", date(2025, 7, 31), "July billing", recognition_lines(STANDING_FACTS.award(CITY), 4000))
        bank = [BankLine("BL-1", date(2025, 7, 6), -10000, "CHECK 6001", "6001")]

        first = close_year(books_of([rent, billing], bank))
        (finding,) = first.months[6].findings
        self.assertEqual((finding.rule, finding.entry_ids, finding.cents), ("allocation_differs_from_basis", ("R1",), 1000))
        self.assertIsNotNone(finding.correction)

        month_end_fix = Entry(
            "AJE-1", date(2025, 7, 31), "Month-end rent reclass",
            (
                credit(Coding("rent", "tutoring", CITY, "occupancy"), 500),
                debit(Coding("rent", "food_pantry"), 1000),
                credit(Coding("rent", "management"), 500),
                *recognition_lines(STANDING_FACTS.award(CITY), -500),
            ),
        )
        reclosed = close_year(books_of([rent, billing, month_end_fix], bank))
        self.assertEqual(reclosed.months[6].findings, ())
        self.assertEqual(reclosed.corrections, ())

    def test_rule_1_handles_unallocated_shared_cost_without_crashing(self):
        unallocated = Entry("R1", date(2025, 7, 2), "Unallocated rent", (debit(Coding("rent"), 10000), credit(GIFTS, 10000)))
        year_close = close_year(books_of([unallocated], []))
        (finding,) = year_close.months[6].findings
        self.assertEqual((finding.rule, finding.entry_ids, finding.cents), ("allocation_differs_from_basis", ("R1",), 10000))
        self.assertTrue(finding.correction.is_balanced)
        repaired = books_after_rules(books_of([unallocated], []), year_close)
        self.assertEqual(close_year(repaired).months[6].findings, ())
        self.assertEqual(charged_cents(STANDING_FACTS, repaired.entries, CITY, "occupancy", in_month=7), 3500)

    def test_rule_1_flags_missing_award_on_shared_cost_with_right_and_wrong_shares(self):
        right_pct_no_award = Entry(
            "R1", date(2025, 7, 2), "Rent missing city award",
            (
                debit(Coding("rent", "tutoring"), 3500),
                debit(Coding("rent", "food_pantry"), 4000),
                debit(Coding("rent", "management"), 1500),
                debit(Coding("rent", "fundraising"), 1000),
                credit(GIFTS, 10000),
            ),
        )
        close_right_pct = close_year(books_of([right_pct_no_award], []))
        (finding,) = close_right_pct.months[6].findings
        self.assertEqual((finding.rule, finding.entry_ids, finding.cents), ("allocation_differs_from_basis", ("R1",), 3500))
        repaired = books_after_rules(books_of([right_pct_no_award], []), close_right_pct)
        self.assertEqual(charged_cents(STANDING_FACTS, repaired.entries, CITY, "occupancy", in_month=7), 3500)
        self.assertEqual(close_year(repaired).months[6].findings, ())

        wrong_pct_no_award = Entry(
            "R2", date(2025, 7, 2), "Rent stale and missing city award",
            (
                debit(Coding("rent", "tutoring"), 4000),
                debit(Coding("rent", "food_pantry"), 3000),
                debit(Coding("rent", "management"), 2000),
                debit(Coding("rent", "fundraising"), 1000),
                credit(GIFTS, 10000),
            ),
        )
        close_wrong_pct = close_year(books_of([wrong_pct_no_award], []))
        (finding_wrong,) = close_wrong_pct.months[6].findings
        self.assertEqual(finding_wrong.rule, "allocation_differs_from_basis")
        repaired_wrong = books_after_rules(books_of([wrong_pct_no_award], []), close_wrong_pct)
        self.assertEqual(charged_cents(STANDING_FACTS, repaired_wrong.entries, CITY, "occupancy", in_month=7), 3500)
        self.assertEqual(close_year(repaired_wrong).months[6].findings, ())

    def test_rule_2_takes_unallowable_account_off_federal_award_and_respects_month_end_aje(self):
        bad_coding = Coding("fundraising_appeals", "fundraising", CITY, "supplies")
        appeal = Entry("A1", date(2025, 3, 10), "Appeal on city grant", (debit(bad_coding, 5000), credit(GIFTS, 5000)))
        billing = Entry("B1", date(2025, 3, 31), "March billing", recognition_lines(STANDING_FACTS.award(CITY), 5000))

        first = close_year(books_of([appeal, billing], []))
        (finding,) = first.months[2].findings
        self.assertEqual((finding.rule, finding.entry_ids, finding.award, finding.cents), ("unallowable_account_on_federal_award", ("A1",), CITY, 5000))

        month_end_aje = Entry(
            "AJE-1", date(2025, 3, 31), "Move appeal off federal award",
            (credit(bad_coding, 5000), debit(bad_coding.without_award(), 5000), *recognition_lines(STANDING_FACTS.award(CITY), -5000)),
        )
        self.assertEqual(close_year(books_of([appeal, billing, month_end_aje], [])).months[2].findings, ())

    def test_rule_3_takes_outside_period_cost_off_award_and_respects_month_end_aje(self):
        late_coding = Coding("program_supplies", "tutoring", CITY, "supplies")
        late = Entry("L1", date(2025, 10, 12), "Supplies after period", (debit(late_coding, 8000), credit(GIFTS, 8000)))
        billing = Entry("B1", date(2025, 10, 31), "Oct billing", recognition_lines(STANDING_FACTS.award(CITY), 8000))

        first = close_year(books_of([late, billing], []))
        (finding,) = first.months[9].findings
        self.assertEqual((finding.rule, finding.entry_ids, finding.award, finding.cents), ("charged_outside_award_period", ("L1",), CITY, 8000))

        month_end_aje = Entry(
            "AJE-1", date(2025, 10, 31), "Remove outside-period cost",
            (credit(late_coding, 8000), debit(late_coding.without_award(), 8000), *recognition_lines(STANDING_FACTS.award(CITY), -8000)),
        )
        self.assertEqual(close_year(books_of([late, billing, month_end_aje], [])).months[9].findings, ())

    def test_rule_4_lists_wrong_purpose_as_open_and_clears_on_month_end_aje(self):
        wrong = Coding("field_trips", "tutoring", BRAMBLE_BROOK)
        trip = Entry("T1", date(2025, 4, 8), "Tutoring trip on pantry grant", (debit(wrong, 9000), credit(GIFTS, 9000)))
        release = Entry("R1", date(2025, 4, 30), "April release", release_lines(STANDING_FACTS.award(BRAMBLE_BROOK), 9000))
        grant = Entry("G1", date(2025, 1, 5), "Grant", (debit(CASH, 50000), credit(Coding("contributions_with_donor_restrictions", award=BRAMBLE_BROOK), 50000)))

        first = close_year(books_of([grant, trip, release], []))
        (finding,) = first.months[3].findings
        self.assertEqual((finding.rule, finding.entry_ids, finding.award, finding.cents, finding.correction), ("charged_outside_award_purpose", ("T1",), BRAMBLE_BROOK, 9000, None))

        month_end_aje = Entry(
            "AJE-1", date(2025, 4, 30), "Remove tutoring trip from pantry grant",
            (credit(wrong, 9000), debit(wrong.without_award(), 9000), *release_lines(STANDING_FACTS.award(BRAMBLE_BROOK), -9000)),
        )
        self.assertEqual(close_year(books_of([grant, trip, release, month_end_aje], [])).months[3].findings, ())

    def test_rule_5_caps_overspent_budget_line_and_flags_missing_budget_line(self):
        supplies_budget = STANDING_FACTS.award(CITY).budget_for("supplies")
        on_supplies = Coding("program_supplies", "tutoring", CITY, "supplies")
        early = Entry("S1", date(2025, 8, 5), "Within budget", (debit(on_supplies, supplies_budget - 1000), credit(GIFTS, supplies_budget - 1000)))
        crossing = Entry("S2", date(2025, 8, 20), "Over budget", (debit(on_supplies, 3500), credit(GIFTS, 3500)))
        billing = Entry("B1", date(2025, 8, 31), "Aug billing", recognition_lines(STANDING_FACTS.award(CITY), supplies_budget + 2500))

        first = close_year(books_of([early, crossing, billing], []))
        (finding,) = first.months[7].findings
        self.assertEqual((finding.rule, finding.entry_ids, finding.award, finding.cents), ("budget_line_overspent", ("S2",), CITY, 2500))
        repaired = books_after_rules(books_of([early, crossing, billing], []), first)
        self.assertEqual(charged_cents(STANDING_FACTS, repaired.entries, CITY, "supplies"), supplies_budget)
        self.assertEqual(close_year(repaired).months[7].findings, ())

        no_line = Coding("program_supplies", "tutoring", CITY, None)
        unbudgeted = Entry("U1", date(2025, 2, 10), "Missing budget line", (debit(no_line, 99999999), credit(GIFTS, 99999999)))
        unbudgeted_billing = Entry("B2", date(2025, 2, 28), "Feb billing", recognition_lines(STANDING_FACTS.award(CITY), 99999999))
        (unbudgeted_finding,) = close_year(books_of([unbudgeted, unbudgeted_billing], [])).months[1].findings
        self.assertEqual(
            (unbudgeted_finding.rule, unbudgeted_finding.entry_ids, unbudgeted_finding.award, unbudgeted_finding.cents, unbudgeted_finding.correction),
            ("unbudgeted_award_charge", ("U1",), CITY, 99999999, None),
        )

    def test_a_cost_charged_to_the_subaward_but_never_billed_is_billed_by_rule(self):
        on_personnel_line = Coding("salaries", "tutoring", CITY, "personnel")
        books = books_of([Entry("A", date(2025, 2, 10), "unbilled cost", (debit(on_personnel_line, 10000), credit(GIFTS, 10000)))], [])
        year_close = close_year(books)
        (finding,) = year_close.months[1].findings
        self.assertEqual((finding.rule, finding.award, finding.cents), ("recognition_differs_from_charges", CITY, 10000))
        receivable = sum(
            line.net_debit_cents for entry in books_after_rules(books, year_close).entries for line in entry.lines
            if line.coding.account == "grants_receivable"
        )
        self.assertEqual(receivable, 10000)

    def test_rule_7_and_8_reverse_early_timed_release_release_when_due_and_respect_month_end_aje(self):
        alder = STANDING_FACTS.award(ALDER)
        gift = Entry("G1", date(2025, 3, 12), "Timed gift", (debit(CASH, 1500000), credit(Coding("contributions_with_donor_restrictions", award=ALDER), 1500000)))
        early = Entry("E1", date(2025, 4, 15), "Early release", release_lines(alder, 1500000))

        first = close_year(books_of([gift, early], []))
        (april_finding,) = first.months[3].findings
        (july_finding,) = first.months[6].findings
        self.assertEqual((april_finding.rule, april_finding.entry_ids, april_finding.award, april_finding.cents), ("released_before_time_restriction", ("E1",), ALDER, 1500000))
        self.assertEqual((july_finding.rule, july_finding.award, july_finding.cents), ("restriction_met_not_released", ALDER, 1500000))

        aje_april = Entry("AJE-4", date(2025, 4, 30), "Reverse early release", release_lines(alder, -1500000))
        aje_july = Entry("AJE-7", date(2025, 7, 31), "Release timed gift", release_lines(alder, 1500000))
        reclosed = close_year(books_of([gift, early, aje_april, aje_july], []))
        self.assertEqual(reclosed.corrections, ())
        self.assertEqual([finding for month in reclosed.months for finding in month.findings], [])

    def test_rule_8_does_not_reverse_over_released_timed_gift_and_rule_9_flags_it(self):
        alder = STANDING_FACTS.award(ALDER)
        gift = Entry("G1", date(2025, 3, 12), "Timed gift", (debit(CASH, 1500000), credit(Coding("contributions_with_donor_restrictions", award=ALDER), 1500000)))
        over_release = Entry("R1", date(2025, 7, 1), "Over-released timed gift", release_lines(alder, 1550000))

        year_close = close_year(books_of([gift, over_release], []))
        self.assertEqual(year_close.corrections, ())
        (finding,) = year_close.months[6].findings
        self.assertEqual((finding.rule, finding.award, finding.cents, finding.correction), ("restricted_balance_overdrawn", ALDER, -50000, None))
        self.assertEqual([len(month.findings) for month in year_close.months], [0] * 6 + [1] + [0] * 5)

    def test_a_grant_spent_past_what_was_given_is_listed_without_a_correction(self):
        on_the_pantry_grant = Coding("food_purchases", "food_pantry", BRAMBLE_BROOK)
        released_out = Coding("released_out_of_with_donor_restrictions", award=BRAMBLE_BROOK)
        released_in = Coding("released_into_without_donor_restrictions", award=BRAMBLE_BROOK)
        books = books_of(
            [
                Entry("A", date(2025, 1, 3), "grant received", (debit(CASH, 5000), credit(Coding("contributions_with_donor_restrictions", award=BRAMBLE_BROOK), 5000))),
                Entry("B", date(2025, 1, 20), "food", (debit(on_the_pantry_grant, 8000), credit(GIFTS, 8000))),
                Entry("C", date(2025, 1, 31), "release", (debit(released_out, 8000), credit(released_in, 8000))),
            ],
            [],
        )
        (finding,) = close_year(books).months[0].findings
        self.assertEqual((finding.rule, finding.award, finding.cents, finding.correction), ("restricted_balance_overdrawn", BRAMBLE_BROOK, -3000, None))


class ClosingGeneratedYears(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generated = [generate(seed) for seed in SEEDS]
        cls.closes = [close_year(generated.books) for generated in cls.generated]

    def test_clean_books_raise_nothing_and_reconcile_every_month(self):
        for generated in self.generated:
            year_close = close_year(generated.clean_books)
            self.assertEqual(year_close.corrections, (), generated.answer_key.seed)
            for month in year_close.months:
                self.assertEqual((month.findings, month.open_items), ((), ()), (generated.answer_key.seed, month.month))
                self.assertEqual(month.book_cash_cents - month.bank_cents, month.outstanding_cents, (generated.answer_key.seed, month.month))

    def test_clean_books_clear_every_bank_line(self):
        for generated in self.generated:
            cleared = sum(month.bank_lines_cleared for month in close_year(generated.clean_books).months)
            self.assertEqual(cleared, len(generated.clean_books.bank_lines), generated.answer_key.seed)

    def test_clean_months_of_the_recorded_books_raise_nothing(self):
        for generated, year_close in zip(self.generated, self.closes):
            for month in generated.answer_key.clean_months:
                closed = year_close.months[month - 1]
                self.assertEqual((closed.findings, closed.open_items), ((), ()), (generated.answer_key.seed, month))

    def test_nothing_is_raised_in_a_month_the_key_does_not_name(self):
        for generated, year_close in zip(self.generated, self.closes):
            months_named = {month for error in generated.answer_key.errors for month in error.months_affected}
            months_raised = {month.month for month in year_close.months if month.findings or month.open_items}
            self.assertTrue(months_raised <= months_named, (generated.answer_key.seed, months_raised - months_named))

    def test_each_seeded_error_meets_the_outcome_the_key_expects(self):
        for generated, year_close in zip(self.generated, self.closes):
            settled = [finding for month in year_close.months for finding in month.settled]
            unsettled = [item for month in year_close.months for item in month.cannot_settle]
            for error in generated.answer_key.errors:
                where = (generated.answer_key.seed, error.id, error.kind, error.variant)
                points_at_error = lambda item: bool(
                    set(item.entry_ids) & set(error.entry_ids) or set(getattr(item, "bank_line_ids", ())) & set(error.bank_line_ids)
                )
                was_settled = any(points_at_error(finding) for finding in settled)
                was_left_open = any(points_at_error(item) for item in unsettled)
                self.assertEqual(
                    (was_settled, was_left_open),
                    {"settled": (True, False), "open": (False, True), "unseen": (False, False)}[error.rules_outcome],
                    where,
                )

    def test_one_item_is_left_open_for_each_error_the_rules_cannot_settle(self):
        for generated, year_close in zip(self.generated, self.closes):
            unsettled = [item for month in year_close.months for item in month.cannot_settle]
            expected = [error for error in generated.answer_key.errors if error.rules_outcome == "open"]
            self.assertEqual(len(unsettled), len(expected), generated.answer_key.seed)

    def test_the_rules_corrections_equal_the_keys_for_every_error_they_settle(self):
        for generated, year_close in zip(self.generated, self.closes):
            key_corrections = [
                entry for error in generated.answer_key.errors if error.rules_outcome == "settled" for entry in error.correction
            ]
            self.assertTrue(
                same_activity(books_after_rules(generated.books, year_close).entries, [*generated.books.entries, *key_corrections]),
                generated.answer_key.seed,
            )

    def test_every_correction_the_rules_post_balances_and_leaves_cash_alone(self):
        for year_close in self.closes:
            for entry in year_close.corrections:
                self.assertTrue(entry.is_balanced, entry.id)
                self.assertEqual(entry.net_debit_cents_on("operating_checking"), 0, entry.id)

    def test_closing_twice_gives_the_same_result(self):
        self.assertEqual(close_year(self.generated[0].books), self.closes[0])

    def test_posting_all_answer_key_corrections_recloses_cleanly(self):
        for generated in self.generated:
            seed = generated.answer_key.seed
            all_key_corrections = tuple(entry for error in generated.answer_key.errors for entry in error.correction)
            repaired = replace(generated.books, entries=(*generated.books.entries, *all_key_corrections))
            reclose = close_year(repaired)
            self.assertEqual(reclose.corrections, (), seed)
            for month in reclose.months:
                self.assertEqual((month.findings, month.open_items), ((), ()), (seed, month.month))
                self.assertEqual(month.book_cash_cents - month.bank_cents, month.outstanding_cents, (seed, month.month))
            self.assertEqual(sum(month.bank_lines_cleared for month in reclose.months), len(generated.books.bank_lines), seed)
            self.assertTrue(same_activity(books_after_rules(repaired, reclose).entries, generated.clean_books.entries), seed)

    def test_grants_receivable_reconciles_without_leaking_unseen_unallowable_cost(self):
        for generated, year_close in zip(self.generated, self.closes):
            seed = generated.answer_key.seed
            organisation = generated.books.organisation
            after_rules = books_after_rules(generated.books, year_close)
            for month in range(1, 13):
                month_end = last_day_of_month(organisation.fiscal_year, month)
                expected_balance = charged_cents(organisation, after_rules.entries, CITY, in_month=month) if month <= 9 else 0
                self.assertEqual(grants_receivable_balance(after_rules.entries, month_end), expected_balance, (seed, month))
            year_end = date(organisation.fiscal_year, 12, 31)
            self.assertEqual(grants_receivable_balance(after_rules.entries, year_end), 0, seed)
            by_memo = next(error for error in generated.answer_key.errors if (error.kind, error.variant) == ("unallowable_cost", "by_memo"))
            memo_entry = next(entry for entry in generated.books.entries if entry.id == by_memo.entry_ids[0])
            unallowable_cents = -memo_entry.net_debit_cents_on("operating_checking")
            self.assertEqual(grants_receivable_balance(generated.clean_books.entries, year_end), -unallowable_cents, seed)
        unseeded = generate(SEEDS[0], only_errors=[])
        self.assertEqual(grants_receivable_balance(unseeded.clean_books.entries, date(2025, 12, 31)), 0)


class ClosingBooksTheRulesAlreadyCorrected(unittest.TestCase):
    def test_books_after_rules_raise_only_what_the_rules_could_not_settle(self):
        for seed in SEEDS:
            generated = generate(seed)
            first = close_year(generated.books)
            second = close_year(books_after_rules(generated.books, first))
            self.assertEqual([finding for month in second.months for finding in month.settled], [], seed)
            self.assertEqual(
                sorted((item.month, tuple(item.entry_ids)) for month in second.months for item in month.cannot_settle),
                sorted((item.month, tuple(item.entry_ids)) for month in first.months for item in month.cannot_settle),
                seed,
            )


if __name__ == "__main__":
    unittest.main()
