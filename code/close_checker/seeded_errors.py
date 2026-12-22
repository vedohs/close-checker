"""Plans the errors seeded into a clean year: which entries each one alters, in which month, and what a rules-only close is expected to make of it."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import date, timedelta

from close_checker.award_accounting import shared_cost_lines
from close_checker.ledger import Coding, Entry, Line
from close_checker.money import dollars
from close_checker.organisation import OPERATING_CHECKING
from close_checker.year_of_activity import (
    BRAMBLE_BROOK,
    CITY,
    FISCAL_YEAR,
    FOOD_PANTRY,
    FOOD_PURCHASES,
    FORMER_SPACE_BASIS,
    INSURANCE,
    PROGRAM_SUPPLIES,
    RENT,
    TUTORING,
    UTILITIES,
    YearOfActivity,
)

SETTLED, OPEN, UNSEEN = "settled", "open", "unseen"


@dataclass(frozen=True)
class PlannedError:
    id: str
    kind: str
    variant: str | None
    month: int
    what_happened: str
    accepted_causes: tuple[str, ...]
    rules_outcome: str
    replaced: tuple[Entry, ...] = ()
    added: tuple[Entry, ...] = ()
    removed: tuple[str, ...] = ()
    bank_movements: tuple[str, ...] = ()

    @property
    def evidence_keys(self) -> tuple[str, ...]:
        return tuple(entry.id for entry in (*self.replaced, *self.added))


def apply_errors(entries_by_key: Mapping[str, Entry], errors: Iterable[PlannedError]) -> dict[str, Entry]:
    recorded = dict(entries_by_key)
    for error in errors:
        for key in error.removed:
            del recorded[key]
        for entry in (*error.replaced, *error.added):
            recorded[entry.id] = entry
    return recorded


def plan_errors(year: YearOfActivity, seed: int) -> tuple[tuple[PlannedError, ...], tuple[int, ...]]:
    rng = random.Random(f"seeded-errors-{seed}")
    release_month = rng.choice((4, 5, 6))
    stale_months = (7, 8, 9) if rng.random() < 0.5 else (7, 8)
    crossing_month = year.entries[year.budget_crossing_key].date.month
    outside_period_month = rng.choice((10, 11))
    months_already_taken = {release_month, *stale_months, crossing_month, outside_period_month}
    reserved_clean_months = tuple(sorted(rng.sample(sorted(set(range(1, 13)) - months_already_taken), 3)))
    open_months = [month for month in range(1, 13) if month not in reserved_clean_months]
    while_award_runs = [month for month in open_months if month <= 9]

    planner = _Planner(year, rng)
    drafts = [
        planner.amount_keyed_wrong(open_months),
        planner.amount_keyed_wrong(open_months),
        planner.entered_twice(open_months),
        planner.entered_twice(open_months),
        planner.bank_fee_not_recorded(open_months),
        planner.charged_outside_purpose(open_months),
        planner.charged_plausibly_to_wrong_award(open_months),
        planner.unallowable_by_account(while_award_runs),
        planner.unallowable_by_memo([month for month in while_award_runs if month >= 2]),
        planner.released_before_time_restriction(release_month),
        planner.budget_line_overspent(),
        planner.charged_outside_award_period(outside_period_month),
        planner.stale_allocation_basis(stale_months),
    ]
    in_order = sorted(drafts, key=lambda error: (error.month, error.kind, error.variant or "", error.what_happened))
    return tuple(replace(error, id=f"E{position:02d}") for position, error in enumerate(in_order, start=1)), reserved_clean_months


class _Planner:
    def __init__(self, year: YearOfActivity, rng: random.Random):
        self.year = year
        self.rng = rng
        self.taken: set[str] = set()

    def pick(self, kinds: tuple[str, ...], months: Iterable[int], suits: Callable[[Entry], bool] = lambda entry: True) -> Entry:
        months = set(months)
        candidates = [
            entry for key, entry in self.year.entries.items()
            if self.year.kind_of[key] in kinds and entry.date.month in months and key not in self.taken and suits(entry)
        ]
        chosen = self.rng.choice(candidates)
        self.taken.add(chosen.id)
        return chosen

    def amount_keyed_wrong(self, months) -> PlannedError:
        entry = self.pick(("appeal", "field_trip"), months, lambda entry: bool(_places_to_swap(_paid_cents(entry))))
        paid = _paid_cents(entry)
        digits = list(str(paid))
        place = self.rng.choice(_places_to_swap(paid))
        digits[place], digits[place + 1] = digits[place + 1], digits[place]
        keyed = int("".join(digits))
        return PlannedError(
            "", "amount_keyed_wrong", None, entry.date.month,
            f"Check {entry.payment.reference} was written for {dollars(paid)} and entered as {dollars(keyed)}: two neighbouring digits were swapped.",
            ("amount_keyed_wrong",), OPEN,
            replaced=(_with_paid_cents(entry, keyed),), bank_movements=(entry.id,),
        )

    def entered_twice(self, months) -> PlannedError:
        entry = self.pick(("payroll_service", "software"), months, self._amount_stands_alone)
        again = replace(entry, id=f"{entry.id}-again", date=entry.date + timedelta(days=self.rng.randint(1, 3)), memo=f"{entry.memo} {entry.date:%m/%d}")
        return PlannedError(
            "", "entered_twice", None, entry.date.month,
            f"'{entry.memo}' of {dollars(_paid_cents(entry))} was paid once and entered twice.",
            ("entered_twice",), OPEN,
            replaced=(entry,), added=(again,), bank_movements=(entry.id,),
        )

    def _amount_stands_alone(self, candidate: Entry) -> bool:
        return not any(
            other.id != candidate.id
            and other.payment is not None
            and other.payment.reference is None
            and other.net_debit_cents_on(OPERATING_CHECKING) == candidate.net_debit_cents_on(OPERATING_CHECKING)
            and abs((other.date - candidate.date).days) <= 10
            for other in self.year.entries.values()
        )

    def bank_fee_not_recorded(self, months) -> PlannedError:
        entry = self.pick(("bank_fee",), months)
        return PlannedError(
            "", "bank_fee_not_recorded", None, entry.date.month,
            f"The bank's service fee of {dollars(_paid_cents(entry))} for {entry.date:%B} was never entered.",
            ("not_recorded",), OPEN,
            removed=(entry.id,), bank_movements=(entry.id,),
        )

    def charged_outside_purpose(self, months) -> PlannedError:
        entry = self.pick(("field_trip",), months)
        return PlannedError(
            "", "charged_to_wrong_award", "outside_purpose", entry.date.month,
            f"'{entry.memo}', a tutoring cost paid from general funds, was charged to the pantry grant.",
            ("wrong_award", "outside_award_purpose"), OPEN,
            replaced=(_recoded(entry, lambda coding: Coding(coding.account, coding.function, BRAMBLE_BROOK)),),
        )

    def charged_plausibly_to_wrong_award(self, months) -> PlannedError:
        entry = self.pick(("donor_meal", "gala_catering"), months)
        return PlannedError(
            "", "charged_to_wrong_award", "plausible", entry.date.month,
            f"'{entry.memo}', a fundraising cost, was coded as a pantry food purchase on the pantry grant; only the memo says otherwise.",
            ("wrong_award", "outside_award_purpose"), UNSEEN,
            replaced=(_recoded(entry, lambda coding: Coding(FOOD_PURCHASES, FOOD_PANTRY, BRAMBLE_BROOK)),),
        )

    def unallowable_by_account(self, months) -> PlannedError:
        entry = self.pick(("appeal",), months)
        return PlannedError(
            "", "unallowable_cost", "by_account", entry.date.month,
            f"'{entry.memo}' was charged to the federal subaward, where fundraising costs are unallowable.",
            ("unallowable_cost", "wrong_award"), SETTLED,
            replaced=(_recoded(entry, lambda coding: Coding(coding.account, coding.function, CITY, "supplies")),),
        )

    def unallowable_by_memo(self, months) -> PlannedError:
        entry = self.pick(("tutor_gathering",), months)
        return PlannedError(
            "", "unallowable_cost", "by_memo", entry.date.month,
            f"'{entry.memo}' includes alcohol and was charged to the federal subaward as a program activity.",
            ("unallowable_cost",), UNSEEN,
            replaced=(_recoded(entry, lambda coding: Coding(coding.account, coding.function, CITY, "program_activities")),),
        )

    def released_before_time_restriction(self, month: int) -> PlannedError:
        release = self.year.entries["alder-release"]
        early = date(FISCAL_YEAR, month, 15)
        return PlannedError(
            "", "released_before_time_restriction", None, month,
            f"The Alder family gift was released on {early:%B %d} although it may not be used before July 1.",
            ("released_before_restriction_met",), SETTLED,
            replaced=(replace(release, date=early),),
        )

    def budget_line_overspent(self) -> PlannedError:
        entry = self.year.entries[self.year.budget_crossing_key]
        self.taken.add(entry.id)
        within_budget = next(line.net_debit_cents for line in entry.lines if line.coding.award == CITY)
        on_supplies_line = Coding(PROGRAM_SUPPLIES, TUTORING, CITY, "supplies")
        charged_in_full = replace(entry, lines=(
            Line(on_supplies_line, _paid_cents(entry)),
            Line(Coding(OPERATING_CHECKING), -_paid_cents(entry)),
        ))
        return PlannedError(
            "", "budget_line_overspent", None, entry.date.month,
            f"'{entry.memo}' of {dollars(_paid_cents(entry))} was charged in full to the subaward although only {dollars(within_budget)} of its supplies line was left.",
            ("over_budget_line",), SETTLED,
            replaced=(charged_in_full,),
        )

    def charged_outside_award_period(self, month: int) -> PlannedError:
        entry = self.pick(("tutoring_supplies",), (month,))
        return PlannedError(
            "", "charged_outside_award_period", None, month,
            f"'{entry.memo}' on {entry.date:%B %d} was charged to the subaward, which ended on September 30.",
            ("outside_award_period",), SETTLED,
            replaced=(_recoded(entry, lambda coding: Coding(coding.account, coding.function, CITY, "supplies")),),
        )

    def stale_allocation_basis(self, months: tuple[int, ...]) -> PlannedError:
        split_on_former_shares = []
        for month in months:
            for account in (RENT, UTILITIES, INSURANCE):
                entry = self.year.entries[f"{account}-{month:02d}"]
                self.taken.add(entry.id)
                split_on_former_shares.append(replace(entry, lines=(
                    *shared_cost_lines(self.year.organisation, account, _paid_cents(entry), entry.date, FORMER_SPACE_BASIS),
                    Line(Coding(OPERATING_CHECKING), -_paid_cents(entry)),
                )))
        month_names = ", ".join(date(FISCAL_YEAR, month, 1).strftime("%B") for month in months)
        return PlannedError(
            "", "stale_allocation_basis", None, months[0],
            f"Rent, utilities and insurance for {month_names} were split on the square-footage shares that stopped applying on July 1.",
            ("allocation_basis_not_followed",), SETTLED,
            replaced=tuple(split_on_former_shares),
        )


def _paid_cents(entry: Entry) -> int:
    return -entry.net_debit_cents_on(OPERATING_CHECKING)


def _places_to_swap(cents: int) -> list[int]:
    digits = str(cents)
    return [
        place for place in range(len(digits) - 1)
        if digits[place] != digits[place + 1] and not (place == 0 and digits[1] == "0")
    ]


def _with_paid_cents(entry: Entry, cents: int) -> Entry:
    return replace(entry, lines=tuple(
        Line(line.coding, -cents if line.coding.account == OPERATING_CHECKING else cents) for line in entry.lines
    ))


def _recoded(entry: Entry, recode: Callable[[Coding], Coding]) -> Entry:
    return replace(entry, lines=tuple(
        line if line.coding.account == OPERATING_CHECKING else Line(recode(line.coding), line.net_debit_cents) for line in entry.lines
    ))
