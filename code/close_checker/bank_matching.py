"""Matches the bank's feed to the cash entries in the books, exactly: by reference, by batch total, by equal amount within a few days, and against cash adjusting entries."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

from close_checker.books import BankLine, Books
from close_checker.findings import OpenItem
from close_checker.ledger import Entry, Line
from close_checker.money import dollars
from close_checker.organisation import NET_ASSETS_WITHOUT_DONOR_RESTRICTIONS, OPERATING_CHECKING

DAYS_A_PAYMENT_MAY_TAKE_TO_POST = 5


@dataclass(frozen=True)
class Movement:
    key: str
    entry_ids: tuple[str, ...]
    on: date
    cents: int
    method: str
    reference: str | None


@dataclass(frozen=True)
class BankMonth:
    bank_lines_cleared: int
    outstanding_cents: int
    open_items: tuple[OpenItem, ...]


@dataclass(frozen=True)
class _CashAdjustment:
    entry_id: str
    on: date
    cents: int
    non_cash_accounts: frozenset[str]
    lines: tuple[Line, ...]


@dataclass(frozen=True)
class _PendingItem:
    kind: str
    movement: Movement | None
    bank_line: BankLine | None
    needed_cash_cents: int


def cash_movements(books: Books) -> list[Movement]:
    grouped: dict[str, list[Entry]] = {}
    for entry in books.entries:
        if entry.payment and entry.net_debit_cents_on(OPERATING_CHECKING) != 0:
            grouped.setdefault(entry.payment.batch or entry.id, []).append(entry)
    movements = [
        Movement(
            key=key,
            entry_ids=tuple(entry.id for entry in entries),
            on=max(entry.date for entry in entries),
            cents=sum(entry.net_debit_cents_on(OPERATING_CHECKING) for entry in entries),
            method=entries[0].payment.method,
            reference=entries[0].payment.reference,
        )
        for key, entries in grouped.items()
    ]
    return sorted(movements, key=lambda movement: (movement.on, movement.key))


def _is_opening_cash_entry(entry: Entry, opening_cents: int, fiscal_year: int) -> bool:
    return (
        opening_cents != 0
        and entry.date == date(fiscal_year, 1, 1)
        and entry.net_debit_cents_on(OPERATING_CHECKING) == opening_cents
        and any(line.coding.account == NET_ASSETS_WITHOUT_DONOR_RESTRICTIONS for line in entry.lines)
    )


def _cash_adjustments(books: Books) -> list[_CashAdjustment]:
    adjustments = []
    for entry in books.entries:
        if entry.payment is not None:
            continue
        cents = entry.net_debit_cents_on(OPERATING_CHECKING)
        if cents == 0 or _is_opening_cash_entry(entry, books.opening_bank_balance_cents, books.organisation.fiscal_year):
            continue
        non_cash = frozenset(line.coding.account for line in entry.lines if line.coding.account != OPERATING_CHECKING)
        adjustments.append(_CashAdjustment(entry.id, entry.date, cents, non_cash, entry.lines))
    return sorted(adjustments, key=lambda adjustment: (adjustment.on, adjustment.entry_id))


def _movement_details(books: Books) -> tuple[dict[str, frozenset[str]], dict[str, tuple[Line, ...]]]:
    grouped: dict[str, list[Entry]] = defaultdict(list)
    for entry in books.entries:
        if entry.payment and entry.net_debit_cents_on(OPERATING_CHECKING) != 0:
            grouped[entry.payment.batch or entry.id].append(entry)
    accounts: dict[str, frozenset[str]] = {}
    lines: dict[str, tuple[Line, ...]] = {}
    for key, entries in grouped.items():
        all_lines = tuple(line for entry in entries for line in entry.lines)
        lines[key] = all_lines
        accounts[key] = frozenset(line.coding.account for line in all_lines if line.coding.account != OPERATING_CHECKING)
    return accounts, lines


class BankMatching:
    def __init__(self, books: Books):
        self._organisation = books.organisation
        self._movements = cash_movements(books)
        self._movement_accounts, self._movement_lines = _movement_details(books)
        self._adjustments = _cash_adjustments(books)
        self._bank_lines = sorted(books.bank_lines, key=lambda line: (line.posted, line.id))
        self._movements_settled: set[str] = set()
        self._bank_lines_settled: set[str] = set()
        self._adjustments_used: set[str] = set()
        self._already_listed: set[str] = set()

    def close_month(self, month: int, month_end: date) -> BankMonth:
        posted = [
            line for line in self._bank_lines
            if line.posted <= month_end
            and line.id not in self._bank_lines_settled
            and line.id not in self._already_listed
        ]
        cleared = 0
        pending: list[_PendingItem] = []

        by_reference: dict[str, list[Movement]] = defaultdict(list)
        for movement in self._waiting(month_end):
            if movement.reference:
                by_reference[movement.reference].append(movement)
        for line in posted:
            if not line.reference:
                continue
            candidates = by_reference.get(line.reference)
            if not candidates:
                continue
            exact_index = next((idx for idx, candidate in enumerate(candidates) if candidate.cents == line.net_deposit_cents), None)
            movement = candidates.pop(exact_index if exact_index is not None else 0)
            self._settle(movement, line)
            if movement.cents == line.net_deposit_cents:
                cleared += 1
            else:
                pending.append(_PendingItem("amount_differs_from_bank", movement, line, line.net_deposit_cents - movement.cents))

        for line in posted:
            if line.id in self._bank_lines_settled or line.reference:
                continue
            movement = next(
                (
                    movement for movement in self._waiting(month_end)
                    if movement.reference is None
                    and movement.cents == line.net_deposit_cents
                    and movement.on <= line.posted <= movement.on + timedelta(days=DAYS_A_PAYMENT_MAY_TAKE_TO_POST)
                ),
                None,
            )
            if movement is not None:
                self._settle(movement, line)
                cleared += 1

        for line in posted:
            if line.id not in self._bank_lines_settled:
                pending.append(_PendingItem("bank_line_without_entry", None, line, line.net_deposit_cents))

        for movement in self._waiting(month_end):
            if (month_end - movement.on).days > self._organisation.stale_after_days(movement.method):
                pending.append(_PendingItem("entry_never_reached_bank", movement, None, -movement.cents))

        resolved: set[int] = set()
        for index, item in enumerate(pending):
            if item.movement is None:
                continue
            accounts = self._movement_accounts[item.movement.key]
            if accounts and self._take_adjustment(month, month_end, item.needed_cash_cents, accounts) is not None:
                resolved.add(index)
        for index, item in enumerate(pending):
            if index in resolved:
                continue
            if self._take_adjustment(month, month_end, item.needed_cash_cents) is not None:
                resolved.add(index)

        open_items: list[OpenItem] = []
        for index, item in enumerate(pending):
            if index in resolved:
                if item.kind in ("amount_differs_from_bank", "bank_line_without_entry"):
                    self._bank_lines_settled.add(item.bank_line.id)
                    cleared += 1
                elif item.kind == "entry_never_reached_bank":
                    self._movements_settled.add(item.movement.key)
                continue
            if item.kind == "amount_differs_from_bank":
                open_items.append(OpenItem(
                    "amount_differs_from_bank", month, item.movement.entry_ids, (item.bank_line.id,), item.needed_cash_cents,
                    f"Reference {item.bank_line.reference}: the bank shows {dollars(item.bank_line.net_deposit_cents)}, the books {dollars(item.movement.cents)}.",
                ))
            elif item.kind == "bank_line_without_entry":
                self._already_listed.add(item.bank_line.id)
                open_items.append(OpenItem(
                    "bank_line_without_entry", month, (), (item.bank_line.id,), item.bank_line.net_deposit_cents,
                    f"The bank posted {dollars(item.bank_line.net_deposit_cents)} on {item.bank_line.posted:%b %d} ('{item.bank_line.description}') and no entry matches it.",
                ))
            elif item.kind == "entry_never_reached_bank":
                self._already_listed.add(item.movement.key)
                open_items.append(OpenItem(
                    "entry_never_reached_bank", month, item.movement.entry_ids, (), item.movement.cents,
                    f"Entered on {item.movement.on:%b %d} for {dollars(item.movement.cents)} by {item.movement.method}; the bank has not posted it.",
                ))

        outstanding_cents = 0
        for movement in self._waiting(month_end):
            if self._take_exact_reversal(month, month_end, movement) is not None:
                self._movements_settled.add(movement.key)
            else:
                outstanding_cents += movement.cents
        return BankMonth(cleared, outstanding_cents, tuple(open_items))

    def _waiting(self, month_end: date) -> list[Movement]:
        return [
            movement for movement in self._movements
            if movement.on <= month_end
            and movement.key not in self._movements_settled
            and movement.key not in self._already_listed
        ]

    def _settle(self, movement: Movement, line: BankLine) -> None:
        self._movements_settled.add(movement.key)
        self._bank_lines_settled.add(line.id)

    def _take_adjustment(
        self,
        month: int,
        month_end: date,
        needed_cents: int,
        accounts: frozenset[str] | None = None,
    ) -> _CashAdjustment | None:
        candidates = [
            adjustment for adjustment in self._adjustments
            if adjustment.entry_id not in self._adjustments_used
            and adjustment.on <= month_end
            and adjustment.cents == needed_cents
            and (accounts is None or bool(adjustment.non_cash_accounts & accounts))
        ]
        if not candidates:
            return None
        chosen = min(candidates, key=lambda adj: (adj.on.month != month, abs((month_end - adj.on).days), adj.entry_id))
        self._adjustments_used.add(chosen.entry_id)
        return chosen

    def _take_exact_reversal(self, month: int, month_end: date, movement: Movement) -> _CashAdjustment | None:
        expected = Counter((line.coding, -line.net_debit_cents) for line in self._movement_lines[movement.key])
        candidates = [
            adjustment for adjustment in self._adjustments
            if adjustment.entry_id not in self._adjustments_used
            and adjustment.on <= month_end
            and adjustment.cents == -movement.cents
            and Counter((line.coding, line.net_debit_cents) for line in adjustment.lines) == expected
        ]
        if not candidates:
            return None
        chosen = min(candidates, key=lambda adj: (adj.on.month != month, abs((month_end - adj.on).days), adj.entry_id))
        self._adjustments_used.add(chosen.entry_id)
        return chosen
