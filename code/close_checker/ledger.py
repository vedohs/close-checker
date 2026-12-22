"""Double-entry journal in integer cents: lines coded by account, function, award and budget line, and the monthly activity they add up to."""

from __future__ import annotations

import calendar
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Coding:
    account: str
    function: str | None = None
    award: str | None = None
    budget_line: str | None = None

    def without_award(self) -> Coding:
        return Coding(self.account, self.function)

    @property
    def reading_order(self) -> tuple[str, str, str, str]:
        return (self.account, self.function or "", self.award or "", self.budget_line or "")


@dataclass(frozen=True)
class Line:
    coding: Coding
    net_debit_cents: int


@dataclass(frozen=True)
class Payment:
    method: str
    reference: str | None = None
    batch: str | None = None


@dataclass(frozen=True)
class Entry:
    id: str
    date: date
    memo: str
    lines: tuple[Line, ...]
    payment: Payment | None = None

    @property
    def is_balanced(self) -> bool:
        return sum(line.net_debit_cents for line in self.lines) == 0

    def net_debit_cents_on(self, account: str) -> int:
        return sum(line.net_debit_cents for line in self.lines if line.coding.account == account)


Activity = dict[tuple[int, Coding], int]


def debit(coding: Coding, cents: int) -> Line:
    return Line(coding, cents)


def credit(coding: Coding, cents: int) -> Line:
    return Line(coding, -cents)


def last_day_of_month(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def activity_by_month(entries: Iterable[Entry]) -> Activity:
    totals: Activity = defaultdict(int)
    for entry in entries:
        for line in entry.lines:
            totals[(entry.date.month, line.coding)] += line.net_debit_cents
    return {key: cents for key, cents in totals.items() if cents != 0}


def same_activity(one: Iterable[Entry], other: Iterable[Entry]) -> bool:
    return activity_by_month(one) == activity_by_month(other)


def adjusting_entries(recorded: Iterable[Entry], intended: Iterable[Entry], year: int, id_prefix: str, memo: str) -> tuple[Entry, ...]:
    recorded_activity = activity_by_month(recorded)
    intended_activity = activity_by_month(intended)
    lines_by_month: dict[int, list[Line]] = defaultdict(list)
    for key in sorted(set(recorded_activity) | set(intended_activity), key=lambda key: (key[0], key[1].reading_order)):
        month, coding = key
        difference = intended_activity.get(key, 0) - recorded_activity.get(key, 0)
        if difference != 0:
            lines_by_month[month].append(Line(coding, difference))
    return tuple(
        Entry(f"{id_prefix}-{month:02d}", last_day_of_month(year, month), memo, tuple(lines))
        for month, lines in sorted(lines_by_month.items())
    )
