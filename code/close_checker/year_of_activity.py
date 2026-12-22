"""Builds the clean year: what one synthetic nonprofit truly spent and received, as journal entries and the bank's feed, before any error is seeded."""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, timedelta

from close_checker.award_accounting import charged_cents, release_lines, shared_cost_lines
from close_checker.books import BankLine
from close_checker.ledger import Coding, Entry, Line, Payment, credit, debit, last_day_of_month
from close_checker.money import split_by_weights
from close_checker.organisation import (
    CONTRIBUTIONS_WITH_DONOR_RESTRICTIONS,
    CONTRIBUTIONS_WITHOUT_DONOR_RESTRICTIONS,
    COST_REIMBURSEMENT,
    GOVERNMENT_GRANT_REVENUE,
    GRANTS_RECEIVABLE,
    NET_ASSETS_WITHOUT_DONOR_RESTRICTIONS,
    OPERATING_CHECKING,
    PURPOSE_RESTRICTED,
    RELEASED_INTO_WITHOUT_DONOR_RESTRICTIONS,
    RELEASED_OUT_OF_WITH_DONOR_RESTRICTIONS,
    TIME_RESTRICTED,
    Account,
    AllocationBasis,
    Award,
    Organisation,
    SharedCostFunding,
)

FISCAL_YEAR = 2025
TUTORING, FOOD_PANTRY, MANAGEMENT, FUNDRAISING = "tutoring", "food_pantry", "management", "fundraising"
CITY, BRAMBLE_BROOK, ALDER = "city_youth_grant", "bramble_brook_foundation_grant", "alder_family_gift"

SALARIES, PAYROLL_TAXES = "salaries", "payroll_taxes"
RENT, UTILITIES, INSURANCE = "rent", "utilities", "insurance"
PROGRAM_SUPPLIES, FOOD_PURCHASES, TRAVEL = "program_supplies", "food_purchases", "travel"
MEALS_AND_EVENTS, FIELD_TRIPS = "meals_and_events", "field_trips"
PROFESSIONAL_FEES, FUNDRAISING_APPEALS, BANK_AND_PROCESSING_FEES = "professional_fees", "fundraising_appeals", "bank_and_processing_fees"

ACCOUNTS = (
    Account(OPERATING_CHECKING, "1000", "Operating checking", "asset"),
    Account(GRANTS_RECEIVABLE, "1200", "Grants receivable", "asset"),
    Account(NET_ASSETS_WITHOUT_DONOR_RESTRICTIONS, "3000", "Net assets without donor restrictions", "net_assets"),
    Account(CONTRIBUTIONS_WITHOUT_DONOR_RESTRICTIONS, "4000", "Contributions without donor restrictions", "revenue"),
    Account(CONTRIBUTIONS_WITH_DONOR_RESTRICTIONS, "4100", "Contributions with donor restrictions", "revenue"),
    Account(GOVERNMENT_GRANT_REVENUE, "4200", "Government grant revenue", "revenue"),
    Account(RELEASED_INTO_WITHOUT_DONOR_RESTRICTIONS, "4900", "Net assets released from restrictions (without donor restrictions)", "revenue"),
    Account(RELEASED_OUT_OF_WITH_DONOR_RESTRICTIONS, "4910", "Net assets released from restrictions (with donor restrictions)", "revenue"),
    Account(SALARIES, "5000", "Salaries", "expense"),
    Account(PAYROLL_TAXES, "5100", "Payroll taxes", "expense"),
    Account(RENT, "5200", "Rent", "expense"),
    Account(UTILITIES, "5210", "Utilities", "expense"),
    Account(INSURANCE, "5220", "Insurance", "expense"),
    Account(PROGRAM_SUPPLIES, "5300", "Program supplies", "expense"),
    Account(FOOD_PURCHASES, "5310", "Food purchases", "expense"),
    Account(FIELD_TRIPS, "5320", "Field trips and admissions", "expense"),
    Account(TRAVEL, "5400", "Travel and mileage", "expense"),
    Account(MEALS_AND_EVENTS, "5500", "Meals and events", "expense"),
    Account(PROFESSIONAL_FEES, "5600", "Professional fees", "expense"),
    Account(FUNDRAISING_APPEALS, "5700", "Fundraising appeals", "expense"),
    Account(BANK_AND_PROCESSING_FEES, "5900", "Bank and processing fees", "expense"),
)

FORMER_SPACE_BASIS = AllocationBasis(date(FISCAL_YEAR, 1, 1), ((TUTORING, 40), (FOOD_PANTRY, 30), (MANAGEMENT, 20), (FUNDRAISING, 10)))
SPACE_BASIS_AFTER_PANTRY_EXPANSION = AllocationBasis(date(FISCAL_YEAR, 7, 1), ((TUTORING, 35), (FOOD_PANTRY, 40), (MANAGEMENT, 15), (FUNDRAISING, 10)))

STAFF = (
    ("Executive director", ((TUTORING, 30), (FOOD_PANTRY, 25), (MANAGEMENT, 30), (FUNDRAISING, 15)), (290000, 330000), None),
    ("Tutoring coordinator", ((TUTORING, 100),), (190000, 220000), CITY),
    ("Tutor, afternoons", ((TUTORING, 100),), (70000, 100000), CITY),
    ("Tutor, evenings", ((TUTORING, 100),), (70000, 100000), CITY),
    ("Pantry coordinator", ((FOOD_PANTRY, 100),), (170000, 200000), BRAMBLE_BROOK),
    ("Development associate", ((FUNDRAISING, 100),), (160000, 190000), None),
    ("Bookkeeper", ((MANAGEMENT, 100),), (90000, 110000), None),
)

SURNAMES = ("Abara", "Lindqvist", "Okafor", "Marchetti", "Tanaka", "Rosales", "Whitfield", "Nakamura", "Petrov", "Oyelaran", "Castellanos", "Bergstrom", "Iyer", "Halloran", "Dubois", "Kimura")
SUPPLY_VENDORS = ("Northside Office Supply", "Bright Minds Books", "Paper and Pencil Co", "Learning Loft")
FOOD_VENDORS = ("Valley Produce Wholesale", "Riverbend Grocers Supply", "Three Rivers Food Co-op", "Sunrise Dairy")
FIELD_TRIP_PLACES = ("Science Center", "City Aquarium", "History Museum", "Planetarium", "Botanical Garden")
GIFT_SIZES_CENTS = (2500, 5000, 5000, 7500, 10000, 10000, 15000, 25000, 25000, 50000, 100000, 150000)
TUTOR_GATHERINGS = (
    "Tutor appreciation dinner - wine and appetizers",
    "Volunteer tutor happy hour - beer and pizza",
    "Tutor thank-you dinner incl. wine",
)


@dataclass(frozen=True)
class Posting:
    days_to_post: int
    statement_text: str


@dataclass(frozen=True)
class YearOfActivity:
    organisation: Organisation
    entries: dict[str, Entry]
    kind_of: dict[str, str]
    bank_lines: tuple[BankLine, ...]
    bank_line_id_of: dict[str, str]
    opening_bank_balance_cents: int
    budget_crossing_key: str


def build_year(seed: int) -> YearOfActivity:
    builder = _Builder(seed)
    builder.opening_balance()
    builder.payroll()
    builder.occupancy()
    builder.tutoring_costs()
    builder.pantry_costs()
    builder.fundraising_and_management_costs()
    builder.gifts()
    builder.timed_gift()
    builder.settle_award_terms()
    builder.city_reimbursements()
    builder.number_the_checks()
    bank_lines, bank_line_id_of = builder.bank_feed()
    return YearOfActivity(
        organisation=builder.organisation,
        entries=dict(sorted(builder.entries.items(), key=lambda item: (item[1].date, item[0]))),
        kind_of=builder.kind_of,
        bank_lines=bank_lines,
        bank_line_id_of=bank_line_id_of,
        opening_bank_balance_cents=builder.opening_cents,
        budget_crossing_key=builder.budget_crossing_key,
    )


def reimburse_city_as_billed(year: YearOfActivity, billed_entries: Mapping[str, Entry]) -> YearOfActivity:
    entries = dict(year.entries)
    bank_lines = list(year.bank_lines)
    bank_index = {line.id: index for index, line in enumerate(bank_lines)}
    billed_values = tuple(billed_entries.values())
    for month in range(1, 10):
        key = f"city-payment-{month:02d}"
        existing = entries[key]
        billed = charged_cents(year.organisation, billed_values, CITY, in_month=month)
        if billed != existing.net_debit_cents_on(OPERATING_CHECKING):
            entries[key] = replace(
                existing,
                lines=(credit(Coding(GRANTS_RECEIVABLE, award=CITY), billed), debit(Coding(OPERATING_CHECKING), billed)),
            )
            line_index = bank_index[year.bank_line_id_of[key]]
            bank_lines[line_index] = replace(bank_lines[line_index], net_deposit_cents=billed)
    return replace(year, entries=entries, bank_lines=tuple(bank_lines))


def _round_up(cents: int, unit: int) -> int:
    return -(-cents // unit) * unit


def _organisation(city_budget: tuple[tuple[str, int], ...], bramble_brook_cents: int, alder_cents: int) -> Organisation:
    year_start, year_end = date(FISCAL_YEAR, 1, 1), date(FISCAL_YEAR, 12, 31)
    return Organisation(
        name="Maplewood Neighbors",
        fiscal_year=FISCAL_YEAR,
        functions=(TUTORING, FOOD_PANTRY, MANAGEMENT, FUNDRAISING),
        accounts=ACCOUNTS,
        awards=(
            Award(
                CITY, "City youth tutoring subaward", COST_REIMBURSEMENT, sum(cents for _, cents in city_budget),
                year_start, date(FISCAL_YEAR, 9, 30), program=TUTORING, budget=city_budget, federal=True,
            ),
            Award(BRAMBLE_BROOK, "Bramble Brook Foundation pantry grant", PURPOSE_RESTRICTED, bramble_brook_cents, year_start, year_end, program=FOOD_PANTRY),
            Award(ALDER, "Alder family gift", TIME_RESTRICTED, alder_cents, year_start, year_end, usable_from=date(FISCAL_YEAR, 7, 1)),
        ),
        shared_cost_accounts=(RENT, UTILITIES, INSURANCE),
        allocation_bases=(FORMER_SPACE_BASIS, SPACE_BASIS_AFTER_PANTRY_EXPANSION),
        shared_cost_funding=(SharedCostFunding(RENT, TUTORING, CITY, "occupancy"),),
        accounts_unallowable_on_federal_awards=(FUNDRAISING_APPEALS,),
        days_before_uncleared_is_stale=(
            ("check", 60), ("ach", 5), ("card", 5), ("payroll", 5), ("deposit", 5), ("payout", 5), ("transfer_in", 5), ("bank_charge", 5),
        ),
    )


class _Builder:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.organisation = _organisation(city_budget=(), bramble_brook_cents=0, alder_cents=0)
        self.entries: dict[str, Entry] = {}
        self.kind_of: dict[str, str] = {}
        self.posting: dict[str, Posting] = {}
        self.opening_cents = 0
        self.alder_cents = 0
        self.budget_crossing_key = ""

    def record(self, key, kind, on, memo, lines, method=None, batch=None, days_to_post=0, statement_text=""):
        lines = tuple(lines)
        payment = None
        if method:
            lines = (*lines, Line(Coding(OPERATING_CHECKING), -sum(line.net_debit_cents for line in lines)))
            payment = Payment(method, None, batch)
            self.posting.setdefault(batch or key, Posting(days_to_post, statement_text))
        self.entries[key] = Entry(key, on, memo, lines, payment)
        self.kind_of[key] = kind

    def day(self, month: int, earliest: int, latest: int) -> date:
        return date(FISCAL_YEAR, month, self.rng.randint(earliest, min(latest, last_day_of_month(FISCAL_YEAR, month).day)))

    def spend(self, key, kind, on, memo, account, function, cents, method, award=None, budget_line=None, statement_text=""):
        charged_to_award = award is not None and self.organisation.award(award).covers(on)
        coding = Coding(account, function, award, budget_line) if charged_to_award else Coding(account, function)
        days_to_post = self.rng.randint(3, 9) if method == "check" else self.rng.randint(0, 2)
        self.record(key, kind, on, memo, (debit(coding, cents),), method, days_to_post=days_to_post, statement_text=statement_text)

    def card_text(self, vendor: str) -> str:
        return f"DEBIT CARD {vendor.upper()[:18]} #{self.rng.randrange(100, 999)}"

    def opening_balance(self):
        self.opening_cents = _round_up(self.rng.randrange(9_000_000, 12_000_000), 10000)
        self.entries["opening"] = Entry(
            "opening", date(FISCAL_YEAR, 1, 1), "Opening balances",
            (debit(Coding(OPERATING_CHECKING), self.opening_cents), credit(Coding(NET_ASSETS_WITHOUT_DONOR_RESTRICTIONS), self.opening_cents)),
        )
        self.kind_of["opening"] = "opening"

    def payroll(self):
        gross_by_title = {title: _round_up(self.rng.randrange(low, high), 500) for title, _, (low, high), _ in STAFF}
        for month in range(1, 13):
            for run_day in (14, 28):
                on = date(FISCAL_YEAR, month, run_day)
                days_to_post = self.rng.randint(0, 1)
                for position, (title, weights, _, funded_by) in enumerate(STAFF):
                    gross = gross_by_title[title]
                    employer_taxes = (gross * 765 + 5000) // 10000
                    lines = (
                        *self._staff_lines(SALARIES, gross, weights, funded_by, "personnel", on),
                        *self._staff_lines(PAYROLL_TAXES, employer_taxes, weights, funded_by, "fringe", on),
                    )
                    self.record(
                        f"payroll-{on:%m%d}-{position}", "payroll", on, f"Payroll {on:%m/%d} - {title}", lines,
                        "payroll", batch=f"PAY-{on.isoformat()}", days_to_post=days_to_post, statement_text=f"ACH DEBIT CREEKSIDE PAYROLL {on:%m%d}",
                    )

    def _staff_lines(self, account, cents, weights, funded_by, city_budget_line, on):
        functions = [function for function, _ in weights]
        shares = split_by_weights(cents, [weight for _, weight in weights])
        lines = []
        for function, share in zip(functions, shares):
            if funded_by == CITY and self.organisation.award(CITY).covers(on):
                coding = Coding(account, function, CITY, city_budget_line)
            elif funded_by == BRAMBLE_BROOK:
                coding = Coding(account, function, BRAMBLE_BROOK)
            else:
                coding = Coding(account, function)
            lines.append(debit(coding, share))
        return lines

    def occupancy(self):
        rent_cents = _round_up(self.rng.randrange(320000, 420000), 5000)
        insurance_cents = _round_up(self.rng.randrange(18000, 26000), 100)
        for month in range(1, 13):
            month_name = date(FISCAL_YEAR, month, 1).strftime("%B")
            on = self.day(month, 1, 3)
            memo = self.rng.choice((f"Rent - {month_name}", f"rent {month_name[:3].lower()}", f"RENT {month:02d}/25 Alder St"))
            self.record(
                f"rent-{month:02d}", RENT, on, memo, shared_cost_lines(self.organisation, RENT, rent_cents, on),
                "check", days_to_post=self.rng.randint(3, 9),
            )
            on = self.day(month, 12, 18)
            self.record(
                f"utilities-{month:02d}", UTILITIES, on, f"Cedar Power and Light - {month_name[:3]} bill",
                shared_cost_lines(self.organisation, UTILITIES, self.rng.randrange(28000, 52000), on),
                "ach", days_to_post=self.rng.randint(0, 1), statement_text="ACH DEBIT CEDAR POWER AND LIGHT",
            )
            on = date(FISCAL_YEAR, month, 5)
            self.record(
                f"insurance-{month:02d}", INSURANCE, on, f"Liability insurance premium {month:02d}/25",
                shared_cost_lines(self.organisation, INSURANCE, insurance_cents, on),
                "ach", days_to_post=self.rng.randint(0, 1), statement_text="ACH DEBIT GRANITE MUTUAL INS",
            )

    def tutoring_costs(self):
        for month in range(1, 13):
            for position in range(self.rng.randint(3, 5)):
                vendor = self.rng.choice(SUPPLY_VENDORS)
                item = self.rng.choice(("workbooks", "pencils and paper", "flash cards", "reading sets", "whiteboard markers"))
                method = "card" if self.rng.random() < 0.7 else "check"
                self.spend(
                    f"tutoring-supplies-{month:02d}-{position}", "tutoring_supplies", self.day(month, 2, 27), f"{vendor} - {item}",
                    PROGRAM_SUPPLIES, TUTORING, self.rng.randrange(4000, 38000), method, CITY, "supplies", self.card_text(vendor),
                )
            for position in range(self.rng.randint(2, 3)):
                self.spend(
                    f"tutor-mileage-{month:02d}-{position}", "tutor_mileage", self.day(month, 4, 26),
                    f"Mileage reimb - {self.rng.choice(SURNAMES)} - home visits", TRAVEL, TUTORING, self.rng.randrange(1800, 9500), "check", CITY, "travel",
                )
            for position in range(self.rng.randint(1, 2)):
                self.spend(
                    f"student-snacks-{month:02d}-{position}", "student_snacks", self.day(month, 3, 26), "Snacks for tutoring sessions",
                    MEALS_AND_EVENTS, TUTORING, self.rng.randrange(6000, 22000), "card", CITY, "program_activities", self.card_text("Corner Market"),
                )
            place = self.rng.choice(FIELD_TRIP_PLACES)
            self.spend(
                f"field-trip-{month:02d}", "field_trip", self.day(month, 3, 18), f"Field trip - {place} admission",
                FIELD_TRIPS, TUTORING, self.rng.randrange(15000, 45000), "check",
            )
            if 2 <= month <= 9:
                self.spend(
                    f"tutor-gathering-{month:02d}", "tutor_gathering", self.day(month, 5, 24), self.rng.choice(TUTOR_GATHERINGS),
                    MEALS_AND_EVENTS, TUTORING, self.rng.randrange(9000, 32000), "card", statement_text=self.card_text("Juniper Tavern"),
                )

    def pantry_costs(self):
        for month in range(1, 13):
            for position in range(self.rng.randint(4, 6)):
                vendor = self.rng.choice(FOOD_VENDORS)
                method = "check" if self.rng.random() < 0.6 else "ach"
                self.spend(
                    f"food-purchase-{month:02d}-{position}", "food_purchase", self.day(month, 2, 27), f"{vendor} - pantry order",
                    FOOD_PURCHASES, FOOD_PANTRY, self.rng.randrange(25000, 140000), method, BRAMBLE_BROOK, None, f"ACH DEBIT {vendor.upper()[:20]}",
                )
            for position in range(self.rng.randint(1, 2)):
                self.spend(
                    f"pantry-supplies-{month:02d}-{position}", "pantry_supplies", self.day(month, 3, 26), "Bags, gloves and shelf labels",
                    PROGRAM_SUPPLIES, FOOD_PANTRY, self.rng.randrange(4000, 20000), "card", BRAMBLE_BROOK, None, self.card_text("Depot Warehouse Club"),
                )

    def fundraising_and_management_costs(self):
        payroll_service_cents = self.rng.randrange(8500, 12000)
        software_cents = self.rng.randrange(4500, 7000)
        for month in range(1, 13):
            self.spend(
                f"appeal-{month:02d}", "appeal", self.day(month, 3, 18), "Donor appeal letter - printing and postage",
                FUNDRAISING_APPEALS, FUNDRAISING, self.rng.randrange(30000, 90000), "check",
            )
            self.spend(
                f"donor-meal-{month:02d}", "donor_meal", self.day(month, 4, 20), f"Donor lunch - {self.rng.choice(SURNAMES)} family",
                MEALS_AND_EVENTS, FUNDRAISING, self.rng.randrange(8000, 26000), "card", statement_text=self.card_text("Harbor Street Bistro"),
            )
            self.spend(
                f"payroll-service-{month:02d}", "payroll_service", self.day(month, 3, 8), "Creekside Payroll service fee",
                PROFESSIONAL_FEES, MANAGEMENT, payroll_service_cents, "ach", statement_text="ACH DEBIT CREEKSIDE SVC FEE",
            )
            self.spend(
                f"software-{month:02d}", "software", self.day(month, 9, 14), "Bookkeeping software subscription",
                PROFESSIONAL_FEES, MANAGEMENT, software_cents, "card", statement_text=self.card_text("Tallymark Books"),
            )
            fee_on = last_day_of_month(FISCAL_YEAR, month)
            self.record(
                f"bank-fee-{month:02d}", "bank_fee", fee_on, f"Bank service fee {fee_on:%b}",
                (debit(Coding(BANK_AND_PROCESSING_FEES, MANAGEMENT), self.rng.randrange(1800, 3000)),),
                "bank_charge", statement_text="MONTHLY SERVICE FEE",
            )
        for month, wording in ((4, "Spring gala catering deposit - Harbor Catering"), (5, "Spring gala catering balance - Harbor Catering")):
            self.spend(
                f"gala-catering-{month:02d}", "gala_catering", self.day(month, 4, 16), wording,
                MEALS_AND_EVENTS, FUNDRAISING, self.rng.randrange(120000, 280000), "check",
            )
        self.spend(
            "audit", "audit", self.day(3, 10, 18), "Annual audit - Whitlock and Reyes CPAs",
            PROFESSIONAL_FEES, MANAGEMENT, _round_up(self.rng.randrange(450000, 650000), 10000), "check",
        )

    def gifts(self):
        for month in range(1, 13):
            for week_day in (6, 13, 20, 27):
                self._deposit_of_gifts(date(FISCAL_YEAR, month, week_day + self.rng.randint(0, 1)), self.rng.randint(4, 8), GIFT_SIZES_CENTS)
            for earliest, latest in ((9, 11), (23, 25)):
                on = self.day(month, earliest, latest)
                gross = self.rng.randrange(150000, 400000)
                processor_fee = (gross * 29 + 500) // 1000 + 30 * self.rng.randint(8, 25)
                self.record(
                    f"online-gifts-{on:%m%d}", "online_gifts", on, f"Quillpay Giving payout - online gifts week of {on:%m/%d}",
                    (credit(Coding(CONTRIBUTIONS_WITHOUT_DONOR_RESTRICTIONS), gross), debit(Coding(BANK_AND_PROCESSING_FEES, FUNDRAISING), processor_fee)),
                    "payout", days_to_post=2, statement_text=f"QUILLPAY GIVING PAYOUT QP{self.rng.randrange(10**6):06d}",
                )
        larger_gifts = (50000, 100000, 150000, 250000, 500000)
        self._deposit_of_gifts(date(FISCAL_YEAR, 5, 17), self.rng.randint(5, 8), larger_gifts)
        self._deposit_of_gifts(date(FISCAL_YEAR, 12, 17), self.rng.randint(6, 9), larger_gifts)

    def _deposit_of_gifts(self, on: date, gift_count: int, sizes: tuple[int, ...]):
        days_to_post = self.rng.randint(0, 1)
        for position in range(gift_count):
            wording = self.rng.choice(("Gift - {} family", "{} donation", "Donation ck - {}"))
            self.record(
                f"gift-{on:%m%d}-{position}", "gift", on, wording.format(self.rng.choice(SURNAMES)),
                (credit(Coding(CONTRIBUTIONS_WITHOUT_DONOR_RESTRICTIONS), self.rng.choice(sizes)),),
                "deposit", batch=f"DEP-{on.isoformat()}", days_to_post=days_to_post, statement_text="DEPOSIT",
            )

    def timed_gift(self):
        self.alder_cents = _round_up(self.rng.randrange(1_000_000, 2_500_000), 100000)
        on = self.day(3, 10, 19)
        self.record(
            "alder-gift", "restricted_gift", on, "Alder family gift - for use from July 1",
            (credit(Coding(CONTRIBUTIONS_WITH_DONOR_RESTRICTIONS, award=ALDER), self.alder_cents),),
            "deposit", batch=f"DEP-{on.isoformat()}-ALDER", days_to_post=self.rng.randint(0, 1), statement_text="DEPOSIT",
        )
        alder = self.organisation.award(ALDER)
        self.entries["alder-release"] = Entry(
            "alder-release", date(FISCAL_YEAR, 7, 1), "Release Alder family gift - time restriction met", release_lines(alder, self.alder_cents),
        )
        self.kind_of["alder-release"] = "timed_release"

    def settle_award_terms(self):
        supplies_charged_to_city = [
            entry for entry in sorted(self.entries.values(), key=lambda entry: (entry.date, entry.id))
            if self.kind_of[entry.id] == "tutoring_supplies" and any(line.coding.award == CITY for line in entry.lines)
        ]
        crossing = self.rng.choice([entry for entry in supplies_charged_to_city if entry.date.month in (8, 9)])
        position = supplies_charged_to_city.index(crossing)
        charged_before = sum(-entry.net_debit_cents_on(OPERATING_CHECKING) for entry in supplies_charged_to_city[:position])
        supplies_budget = _round_up(charged_before + 2000, 50000)
        within_budget = supplies_budget - charged_before
        over_budget = self.rng.randrange(6000, 30000)
        on_supplies_line = Coding(PROGRAM_SUPPLIES, TUTORING, CITY, "supplies")
        self.entries[crossing.id] = replace(crossing, lines=(
            debit(on_supplies_line, within_budget),
            debit(on_supplies_line.without_award(), over_budget),
            credit(Coding(OPERATING_CHECKING), within_budget + over_budget),
        ))
        for later in supplies_charged_to_city[position + 1:]:
            self.entries[later.id] = replace(later, lines=tuple(
                replace(line, coding=line.coding.without_award()) if line.coding.award == CITY else line for line in later.lines
            ))
        self.budget_crossing_key = crossing.id

        entries = tuple(self.entries.values())
        headroom_by_line = {"personnel": 0, "fringe": 0, "travel": 0, "program_activities": 50000, "occupancy": 0}
        city_budget = tuple(
            (line, supplies_budget) if line == "supplies"
            else (line, _round_up(charged_cents(self.organisation, entries, CITY, line) * 110 // 100 + headroom_by_line[line], 50000))
            for line in ("personnel", "fringe", "supplies", "travel", "program_activities", "occupancy")
        )
        bramble_brook_cents = _round_up(charged_cents(self.organisation, entries, BRAMBLE_BROOK) * 108 // 100, 100000)
        self.organisation = _organisation(city_budget, bramble_brook_cents, self.alder_cents)
        on = self.day(1, 6, 10)
        self.record(
            "bramble-brook-award", "restricted_grant", on, "Bramble Brook Foundation - pantry grant 2025",
            (credit(Coding(CONTRIBUTIONS_WITH_DONOR_RESTRICTIONS, award=BRAMBLE_BROOK), bramble_brook_cents),),
            "deposit", batch=f"DEP-{on.isoformat()}-BRAMBLE-BROOK", days_to_post=self.rng.randint(0, 1), statement_text="DEPOSIT",
        )

    def city_reimbursements(self):
        entries = tuple(self.entries.values())
        for month in range(1, 10):
            billed = charged_cents(self.organisation, entries, CITY, in_month=month)
            month_name = date(FISCAL_YEAR, month, 1).strftime("%B")
            self.record(
                f"city-payment-{month:02d}", "grant_payment", self.day(month + 1, 15, 22), f"City reimbursement - {month_name} costs",
                (credit(Coding(GRANTS_RECEIVABLE, award=CITY), billed),),
                "transfer_in", statement_text="ACH CREDIT CITY TREASURER VENDOR PMT",
            )

    def number_the_checks(self):
        check_number = 1000 + self.rng.randrange(1, 400)
        for entry in sorted(self.entries.values(), key=lambda entry: (entry.date, entry.id)):
            if entry.payment and entry.payment.method == "check":
                check_number += 1
                self.entries[entry.id] = replace(entry, payment=replace(entry.payment, reference=str(check_number)))
                self.posting[entry.id] = replace(self.posting[entry.id], statement_text=f"CHECK {check_number}")

    def bank_feed(self) -> tuple[tuple[BankLine, ...], dict[str, str]]:
        cents_by_movement: dict[str, int] = {}
        entry_of_movement: dict[str, Entry] = {}
        for key, entry in self.entries.items():
            if entry.payment:
                movement = entry.payment.batch or key
                cents_by_movement[movement] = cents_by_movement.get(movement, 0) + entry.net_debit_cents_on(OPERATING_CHECKING)
                entry_of_movement[movement] = entry
        drafts = []
        for movement, cents in cents_by_movement.items():
            entry, posting = entry_of_movement[movement], self.posting[movement]
            posted = entry.date + timedelta(days=posting.days_to_post)
            if posted.year == FISCAL_YEAR:
                drafts.append((posted, movement, cents, posting.statement_text, entry.payment.reference))
        bank_lines, bank_line_id_of = [], {}
        for position, (posted, movement, cents, statement_text, reference) in enumerate(sorted(drafts), start=1):
            bank_line = BankLine(f"BL-{position:05d}", posted, cents, statement_text, reference)
            bank_lines.append(bank_line)
            bank_line_id_of[movement] = bank_line.id
        return tuple(bank_lines), bank_line_id_of
