"""Closes the books month by month with rules alone: clears what matches the bank, corrects what a rule settles exactly, and lists what it cannot settle."""

from __future__ import annotations

from dataclasses import dataclass, replace

from close_checker.bank_matching import BankMatching
from close_checker.books import Books
from close_checker.findings import Finding, OpenItem
from close_checker.ledger import Entry, last_day_of_month
from close_checker.organisation import OPERATING_CHECKING
from close_checker.rules import RULES_IN_ORDER


@dataclass(frozen=True)
class MonthClose:
    month: int
    bank_lines_cleared: int
    outstanding_cents: int
    book_cash_cents: int
    bank_cents: int
    findings: tuple[Finding, ...]
    open_items: tuple[OpenItem, ...]

    @property
    def settled(self) -> tuple[Finding, ...]:
        return tuple(finding for finding in self.findings if finding.correction is not None)

    @property
    def cannot_settle(self) -> tuple[Finding | OpenItem, ...]:
        return (*self.open_items, *(finding for finding in self.findings if finding.correction is None))


@dataclass(frozen=True)
class YearClose:
    months: tuple[MonthClose, ...]
    corrections: tuple[Entry, ...]


def close_year(books: Books) -> YearClose:
    organisation = books.organisation
    bank_matching = BankMatching(books)
    working_entries = list(books.entries)
    corrections: list[Entry] = []
    standing_findings_already_listed: set[tuple[str, str | None]] = set()
    months = []
    for month in range(1, 13):
        month_end = last_day_of_month(organisation.fiscal_year, month)
        bank_month = bank_matching.close_month(month, month_end)
        findings: list[Finding] = []
        for rule in RULES_IN_ORDER:
            for finding in rule(organisation, working_entries, month, month_end):
                if finding.correction is not None:
                    correction = replace(finding.correction, id=f"RULE-{month:02d}-{len(corrections) + 1:03d}")
                    corrections.append(correction)
                    working_entries.append(correction)
                    finding = replace(finding, correction=correction)
                elif not finding.entry_ids:
                    if (finding.rule, finding.award) in standing_findings_already_listed:
                        continue
                    standing_findings_already_listed.add((finding.rule, finding.award))
                findings.append(finding)
        months.append(MonthClose(
            month=month,
            bank_lines_cleared=bank_month.bank_lines_cleared,
            outstanding_cents=bank_month.outstanding_cents,
            book_cash_cents=sum(entry.net_debit_cents_on(OPERATING_CHECKING) for entry in working_entries if entry.date <= month_end),
            bank_cents=books.opening_bank_balance_cents + sum(line.net_deposit_cents for line in books.bank_lines if line.posted <= month_end),
            findings=tuple(findings),
            open_items=bank_month.open_items,
        ))
    return YearClose(tuple(months), tuple(corrections))


def books_after_rules(books: Books, year_close: YearClose) -> Books:
    return replace(books, entries=(*books.entries, *year_close.corrections))
