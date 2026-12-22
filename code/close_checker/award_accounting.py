"""What follows from charging a cost to an award: the revenue or release it earns, the month-end entries that record it, and the sums a rule compares."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

from close_checker.ledger import Coding, Entry, Line, last_day_of_month
from close_checker.money import split_by_weights
from close_checker.organisation import (
    CONTRIBUTIONS_WITH_DONOR_RESTRICTIONS,
    COST_REIMBURSEMENT,
    GOVERNMENT_GRANT_REVENUE,
    GRANTS_RECEIVABLE,
    PURPOSE_RESTRICTED,
    RELEASED_INTO_WITHOUT_DONOR_RESTRICTIONS,
    RELEASED_OUT_OF_WITH_DONOR_RESTRICTIONS,
    AllocationBasis,
    Award,
    Organisation,
)


def charged_cents(
    organisation: Organisation,
    entries: Iterable[Entry],
    award_id: str,
    budget_line: str | None = None,
    through: date | None = None,
    in_month: int | None = None,
) -> int:
    return sum(
        line.net_debit_cents
        for entry in entries
        if (through is None or entry.date <= through) and (in_month is None or entry.date.month == in_month)
        for line in entry.lines
        if line.coding.award == award_id
        and organisation.is_expense(line.coding.account)
        and (budget_line is None or line.coding.budget_line == budget_line)
    )


def recognition_lines(award: Award, cents_charged: int) -> tuple[Line, ...]:
    if cents_charged == 0:
        return ()
    if award.kind == COST_REIMBURSEMENT:
        return (
            Line(Coding(GRANTS_RECEIVABLE, award=award.id), cents_charged),
            Line(Coding(GOVERNMENT_GRANT_REVENUE, award=award.id), -cents_charged),
        )
    if award.kind == PURPOSE_RESTRICTED:
        return release_lines(award, cents_charged)
    return ()


def release_lines(award: Award, cents_released: int) -> tuple[Line, ...]:
    return (
        Line(Coding(RELEASED_OUT_OF_WITH_DONOR_RESTRICTIONS, award=award.id), cents_released),
        Line(Coding(RELEASED_INTO_WITHOUT_DONOR_RESTRICTIONS, award=award.id), -cents_released),
    )


def recognised_cents(entries: Iterable[Entry], award: Award, through: date) -> int:
    recognising_account = GOVERNMENT_GRANT_REVENUE if award.kind == COST_REIMBURSEMENT else RELEASED_INTO_WITHOUT_DONOR_RESTRICTIONS
    return -sum(
        line.net_debit_cents
        for entry in entries
        if entry.date <= through
        for line in entry.lines
        if line.coding.award == award.id and line.coding.account == recognising_account
    )


def restricted_balance_cents(entries: Iterable[Entry], award_id: str, through: date) -> int:
    restricted_accounts = (CONTRIBUTIONS_WITH_DONOR_RESTRICTIONS, RELEASED_OUT_OF_WITH_DONOR_RESTRICTIONS)
    return -sum(
        line.net_debit_cents
        for entry in entries
        if entry.date <= through
        for line in entry.lines
        if line.coding.award == award_id and line.coding.account in restricted_accounts
    )


def month_end_entries(organisation: Organisation, entries: Iterable[Entry], month: int) -> list[Entry]:
    entries = tuple(entries)
    month_end = last_day_of_month(organisation.fiscal_year, month)
    recorded: list[Entry] = []
    for award in organisation.awards:
        lines = recognition_lines(award, charged_cents(organisation, entries, award.id, in_month=month))
        if lines:
            wording = "Bill costs incurred" if award.kind == COST_REIMBURSEMENT else "Release restriction for costs incurred"
            recorded.append(Entry(f"month-end-{month:02d}-{award.id}", month_end, f"{wording} - {award.name} - {month_end:%b %Y}", lines))
    return recorded


def shared_cost_lines(
    organisation: Organisation,
    account: str,
    total_cents: int,
    on: date,
    basis: AllocationBasis | None = None,
) -> tuple[Line, ...]:
    basis = basis or organisation.basis_in_force(on)
    weights = dict(basis.weight_by_function)
    shares = split_by_weights(total_cents, [weights.get(function, 0) for function in organisation.functions])
    return tuple(
        Line(organisation.shared_cost_coding(account, function, on), share)
        for function, share in zip(organisation.functions, shares)
        if share != 0
    )
