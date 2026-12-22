"""The rules a close applies to shared costs, award charges and restrictions; each proves a finding and, where the remedy is exact, writes the correcting entry."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import date

from close_checker.award_accounting import charged_cents, recognised_cents, recognition_lines, release_lines, restricted_balance_cents
from close_checker.findings import Finding
from close_checker.ledger import Coding, Entry, Line
from close_checker.money import dollars, split_by_weights
from close_checker.organisation import (
    COST_REIMBURSEMENT,
    PURPOSE_RESTRICTED,
    RELEASED_OUT_OF_WITH_DONOR_RESTRICTIONS,
    TIME_RESTRICTED,
    Organisation,
)


def shared_costs_follow_the_basis(organisation: Organisation, entries: Sequence[Entry], month: int, month_end: date) -> list[Finding]:
    findings = []
    for account in organisation.shared_cost_accounts:
        month_entries = [
            entry for entry in entries
            if entry.date.month == month and any(line.coding.account == account for line in entry.lines)
        ]
        if not month_entries:
            continue
        expected: dict[Coding, int] = defaultdict(int)
        actual: dict[Coding, int] = defaultdict(int)
        for entry in month_entries:
            total = entry.net_debit_cents_on(account)
            if total != 0:
                weights = dict(organisation.basis_in_force(entry.date).weight_by_function)
                shares = split_by_weights(total, [weights.get(function, 0) for function in organisation.functions])
                for function, share in zip(organisation.functions, shares):
                    if share != 0:
                        expected[organisation.shared_cost_coding(account, function, entry.date)] += share
            for line in entry.lines:
                if line.coding.account == account:
                    actual[line.coding] += line.net_debit_cents
        codings = sorted(set(expected) | set(actual), key=lambda coding: coding.reading_order)
        lines: list[Line] = []
        for coding in codings:
            difference = expected[coding] - actual[coding]
            if difference != 0:
                lines.append(Line(coding, difference))
                if coding.award:
                    lines.extend(recognition_lines(organisation.award(coding.award), difference))
        if lines:
            moved = sum(max(expected[coding] - actual[coding], 0) for coding in codings)
            offending = tuple(entry.id for entry in month_entries if entry.net_debit_cents_on(account) != 0) or tuple(
                entry.id for entry in month_entries
            )
            findings.append(Finding(
                "allocation_differs_from_basis", month, offending, None, moved,
                f"{account} in {month_end:%b %Y} is not split on the shares and funding in force; {dollars(moved)} differs from expected coding.",
                Entry("", month_end, f"Rule: re-split {account} on the basis in force", tuple(lines)),
            ))
    return findings


def no_unallowable_account_on_a_federal_award(organisation: Organisation, entries: Sequence[Entry], month: int, month_end: date) -> list[Finding]:
    findings = []
    for coding, cents in _standing_award_charges(organisation, entries, month).items():
        award = organisation.award(coding.award)
        if award.federal and coding.account in organisation.accounts_unallowable_on_federal_awards:
            findings.append(Finding(
                "unallowable_account_on_federal_award", month, _entries_charging(entries, month, coding), award.id, cents,
                f"{dollars(cents)} of {coding.account} is charged to {award.name}; that account is unallowable on a federal award.",
                _uncharge(organisation, coding, cents, month_end, f"Rule: take unallowable {coding.account} off {award.name}"),
            ))
    return findings


def costs_fall_within_the_award_period(organisation: Organisation, entries: Sequence[Entry], month: int, month_end: date) -> list[Finding]:
    findings = []
    outside_net: dict[Coding, int] = defaultdict(int)
    month_end_aje_in_period: dict[Coding, int] = defaultdict(int)
    month_total: dict[Coding, int] = defaultdict(int)
    for entry in entries:
        if entry.date.month != month:
            continue
        for line in entry.lines:
            if not (line.coding.award and organisation.is_expense(line.coding.account)):
                continue
            award = organisation.award(line.coding.award)
            month_total[line.coding] += line.net_debit_cents
            if not award.covers(entry.date):
                outside_net[line.coding] += line.net_debit_cents
            elif entry.date == month_end and entry.payment is None and line.net_debit_cents < 0:
                month_end_aje_in_period[line.coding] += line.net_debit_cents
    for coding in sorted(outside_net, key=lambda item: item.reading_order):
        cents = min(max(outside_net[coding] + month_end_aje_in_period[coding], 0), max(month_total[coding], 0))
        if cents > 0:
            award = organisation.award(coding.award)
            offending = tuple(
                entry.id for entry in entries
                if entry.date.month == month
                and not award.covers(entry.date)
                and any(line.coding == coding and line.net_debit_cents > 0 for line in entry.lines)
            )
            findings.append(Finding(
                "charged_outside_award_period", month, offending, award.id, cents,
                f"{dollars(cents)} in {month_end:%b %Y} is charged to {award.name}, which runs {award.starts:%b %d} to {award.ends:%b %d}.",
                _uncharge(organisation, coding, cents, month_end, f"Rule: take cost outside its period off {award.name}"),
            ))
    return findings


def costs_serve_the_award_program(organisation: Organisation, entries: Sequence[Entry], month: int, month_end: date) -> list[Finding]:
    findings = []
    for coding, cents in _standing_award_charges(organisation, entries, month).items():
        award = organisation.award(coding.award)
        if award.program and coding.function != award.program:
            findings.append(Finding(
                "charged_outside_award_purpose", month, _entries_charging(entries, month, coding), award.id, cents,
                f"{dollars(cents)} coded to {coding.function} is charged to {award.name}, which is for {award.program}; "
                "either the award or the function is wrong.",
            ))
    return findings


def budget_lines_are_not_overspent(organisation: Organisation, entries: Sequence[Entry], month: int, month_end: date) -> list[Finding]:
    findings = []
    standing = _standing_award_charges(organisation, entries, month)
    for award in organisation.awards:
        if not award.budget:
            continue
        for coding, cents in standing.items():
            if coding.award == award.id and (coding.budget_line is None or award.budget_for(coding.budget_line) is None):
                detail = (
                    "with no budget line"
                    if coding.budget_line is None
                    else f"on unknown budget line '{coding.budget_line}'"
                )
                findings.append(Finding(
                    "unbudgeted_award_charge", month, _entries_charging(entries, month, coding), award.id, cents,
                    f"{dollars(cents)} of {coding.account} is charged to {award.name} {detail}; that award requires budgeted lines.",
                ))
        for budget_line, budget_cents in award.budget:
            over = charged_cents(organisation, entries, award.id, budget_line, through=month_end) - budget_cents
            if over <= 0:
                continue
            latest_first = sorted(
                (coding for coding in standing if (coding.award, coding.budget_line) == (award.id, budget_line)),
                key=lambda coding: (_latest_charge_date(entries, month, coding), coding.reading_order),
                reverse=True,
            )
            for coding in latest_first:
                if over <= 0:
                    break
                taken_off = min(over, standing[coding])
                over -= taken_off
                findings.append(Finding(
                    "budget_line_overspent", month, _latest_entries_covering(entries, month, coding, taken_off), award.id, taken_off,
                    f"The {budget_line} line of {award.name} allows {dollars(budget_cents)}; {dollars(taken_off)} in {month_end:%b %Y} is over it.",
                    _uncharge(organisation, coding, taken_off, month_end, f"Rule: take amount over the {budget_line} line off {award.name}"),
                ))
            if over > 0:
                findings.append(Finding(
                    "budget_line_overspent", month, (), award.id, over,
                    f"The {budget_line} line of {award.name} is over by {dollars(over)} from charges in earlier months.",
                ))
    return findings


def recognition_follows_charges(organisation: Organisation, entries: Sequence[Entry], month: int, month_end: date) -> list[Finding]:
    findings = []
    for award in organisation.awards:
        if award.kind not in (COST_REIMBURSEMENT, PURPOSE_RESTRICTED):
            continue
        behind = charged_cents(organisation, entries, award.id, through=month_end) - recognised_cents(entries, award, month_end)
        if behind != 0:
            earned = "billed" if award.kind == COST_REIMBURSEMENT else "released"
            findings.append(Finding(
                "recognition_differs_from_charges", month, (), award.id, behind,
                f"Costs charged to {award.name} and the amount {earned} for them differ by {dollars(behind)}.",
                Entry("", month_end, f"Rule: bring the amount {earned} on {award.name} in line with costs charged", recognition_lines(award, behind)),
            ))
    return findings


def timed_gifts_are_not_released_early(organisation: Organisation, entries: Sequence[Entry], month: int, month_end: date) -> list[Finding]:
    findings = []
    for award in organisation.awards:
        if award.kind != TIME_RESTRICTED or award.usable_from is None:
            continue
        early_net = 0
        month_end_aje_reversal = 0
        month_total = 0
        for entry in entries:
            if entry.date.month != month:
                continue
            for line in entry.lines:
                if line.coding.award != award.id or line.coding.account != RELEASED_OUT_OF_WITH_DONOR_RESTRICTIONS:
                    continue
                month_total += line.net_debit_cents
                if entry.date < award.usable_from:
                    early_net += line.net_debit_cents
                elif entry.date == month_end and entry.payment is None and line.net_debit_cents < 0:
                    month_end_aje_reversal += line.net_debit_cents
        released_early = min(max(early_net + month_end_aje_reversal, 0), max(month_total, 0))
        if released_early > 0:
            releasing = tuple(
                entry.id for entry in entries
                if entry.date.month == month
                and entry.date < award.usable_from
                and any(
                    line.coding.award == award.id
                    and line.coding.account == RELEASED_OUT_OF_WITH_DONOR_RESTRICTIONS
                    and line.net_debit_cents > 0
                    for line in entry.lines
                )
            )
            findings.append(Finding(
                "released_before_time_restriction", month, releasing, award.id, released_early,
                f"{dollars(released_early)} of {award.name} was released before {award.usable_from:%b %d}.",
                Entry("", month_end, f"Rule: reverse early release of {award.name}", release_lines(award, -released_early)),
            ))
    return findings


def timed_gifts_are_released_when_due(organisation: Organisation, entries: Sequence[Entry], month: int, month_end: date) -> list[Finding]:
    findings = []
    for award in organisation.awards:
        if award.kind == TIME_RESTRICTED and award.usable_from is not None and month_end >= award.usable_from:
            still_restricted = restricted_balance_cents(entries, award.id, month_end)
            if still_restricted > 0:
                findings.append(Finding(
                    "restriction_met_not_released", month, (), award.id, still_restricted,
                    f"{award.name} could be used from {award.usable_from:%b %d}; {dollars(still_restricted)} is still held as restricted.",
                    Entry("", month_end, f"Rule: release {award.name}, time restriction met", release_lines(award, still_restricted)),
                ))
    return findings


def restricted_balances_are_not_overdrawn(organisation: Organisation, entries: Sequence[Entry], month: int, month_end: date) -> list[Finding]:
    findings = []
    for award in organisation.awards:
        if award.kind in (PURPOSE_RESTRICTED, TIME_RESTRICTED):
            balance = restricted_balance_cents(entries, award.id, month_end)
            if balance < 0:
                findings.append(Finding(
                    "restricted_balance_overdrawn", month, (), award.id, balance,
                    f"More has been released from {award.name} than was given: the restricted balance is {dollars(balance)}.",
                ))
    return findings


RULES_IN_ORDER = (
    shared_costs_follow_the_basis,
    no_unallowable_account_on_a_federal_award,
    costs_fall_within_the_award_period,
    costs_serve_the_award_program,
    budget_lines_are_not_overspent,
    recognition_follows_charges,
    timed_gifts_are_not_released_early,
    timed_gifts_are_released_when_due,
    restricted_balances_are_not_overdrawn,
)


def _standing_award_charges(organisation: Organisation, entries: Sequence[Entry], month: int) -> dict[Coding, int]:
    net: dict[Coding, int] = defaultdict(int)
    for entry in entries:
        if entry.date.month == month:
            for line in entry.lines:
                if line.coding.award and organisation.is_expense(line.coding.account):
                    net[line.coding] += line.net_debit_cents
    in_order = sorted(net.items(), key=lambda charge: charge[0].reading_order)
    return {coding: cents for coding, cents in in_order if cents > 0}


def _entries_charging(entries: Sequence[Entry], month: int, coding: Coding) -> tuple[str, ...]:
    return tuple(
        entry.id for entry in entries
        if entry.date.month == month and any(line.coding == coding and line.net_debit_cents > 0 for line in entry.lines)
    )


def _latest_charge_date(entries: Sequence[Entry], month: int, coding: Coding) -> date:
    return max(
        entry.date for entry in entries
        if entry.date.month == month and any(line.coding == coding and line.net_debit_cents > 0 for line in entry.lines)
    )


def _latest_entries_covering(entries: Sequence[Entry], month: int, coding: Coding, target_cents: int) -> tuple[str, ...]:
    charging = [
        (entry.date, entry.id, sum(line.net_debit_cents for line in entry.lines if line.coding == coding and line.net_debit_cents > 0))
        for entry in entries
        if entry.date.month == month
    ]
    positive = [(on, entry_id, amount) for on, entry_id, amount in charging if amount > 0]
    positive.sort(key=lambda item: (item[0], item[1]), reverse=True)
    chosen: list[str] = []
    remaining = target_cents
    for _, entry_id, amount in positive:
        chosen.append(entry_id)
        remaining -= amount
        if remaining <= 0:
            break
    return tuple(chosen)


def _uncharge(organisation: Organisation, coding: Coding, cents: int, on: date, memo: str) -> Entry:
    return Entry("", on, memo, (
        Line(coding, -cents),
        Line(coding.without_award(), cents),
        *recognition_lines(organisation.award(coding.award), -cents),
    ))
