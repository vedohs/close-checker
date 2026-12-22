"""Deterministic zero-LLM mechanical solver handling mechanical bank-matching open items left by close_year() to establish an honest non-LLM floor."""

from __future__ import annotations

from collections.abc import Sequence

from close_checker.award_accounting import recognition_lines
from close_checker.books import Books
from close_checker.close import MonthClose
from close_checker.findings import OpenItem
from close_checker.ledger import Coding, Entry, Line
from close_checker.organisation import OPERATING_CHECKING
from close_checker_eval.dataset import CaseLoader, YearFixture, default_case_loader, seeds_for_split
from close_checker_eval.replay import ParsedSubmission, ProposedCorrection, ReplayVerdict, replay_month_submission

BANK_FEE_ACCOUNT = "bank_and_processing_fees"
MANAGEMENT_FUNCTION = "management"


def solve_month_mechanically(books_post_rules: Books, month_close: MonthClose) -> ParsedSubmission:
    organisation = books_post_rules.organisation
    entry_by_id = {entry.id: entry for entry in books_post_rules.entries}
    bank_by_id = {line.id: line for line in books_post_rules.bank_lines}
    corrections: list[ProposedCorrection] = []

    for index, item in enumerate(month_close.open_items, start=1):
        correction = _solve_open_item(organisation, entry_by_id, bank_by_id, item, month_close.month, index)
        if correction is not None:
            corrections.append(correction)
    return ParsedSubmission(tuple(corrections), None)


def _solve_open_item(
    organisation,
    entry_by_id: dict[str, Entry],
    bank_by_id: dict,
    item: OpenItem,
    month: int,
    index: int,
) -> ProposedCorrection | None:
    if item.kind == "amount_differs_from_bank" and len(item.entry_ids) == 1:
        entry = entry_by_id.get(item.entry_ids[0])
        if entry is None:
            return None
        non_cash = [line for line in entry.lines if line.coding.account != OPERATING_CHECKING]
        if len(non_cash) != 1:
            return None
        offset = non_cash[0]
        extra_recognition = (
            recognition_lines(organisation.award(offset.coding.award), -item.cents)
            if offset.coding.award
            else ()
        )
        adjustment = Entry(
            id=f"MECH-{month:02d}-{index:02d}",
            date=entry.date,
            memo=f"Mechanical bank tie-out for {entry.id}",
            lines=(
                Line(Coding(OPERATING_CHECKING), item.cents),
                Line(offset.coding, -item.cents),
                *extra_recognition,
            ),
        )
        return ProposedCorrection(
            cause="amount_keyed_wrong",
            cited_entry_ids=item.entry_ids,
            cited_bank_line_ids=item.bank_line_ids,
            explanation=f"Adjust {entry.id} to match cleared bank amount.",
            entries=(adjustment,),
        )

    if item.kind == "entry_never_reached_bank" and len(item.entry_ids) == 1:
        entry = entry_by_id.get(item.entry_ids[0])
        if entry is None or not entry.lines or not entry.is_balanced:
            return None
        reversal_lines: list[Line] = []
        for line in entry.lines:
            reversal_lines.append(Line(line.coding, -line.net_debit_cents))
            if line.coding.award and organisation.is_expense(line.coding.account):
                reversal_lines.extend(recognition_lines(organisation.award(line.coding.award), -line.net_debit_cents))
        reversal = Entry(
            id=f"MECH-{month:02d}-{index:02d}",
            date=entry.date,
            memo=f"Mechanical reversal of unposted duplicate {entry.id}",
            lines=tuple(reversal_lines),
        )
        return ProposedCorrection(
            cause="entered_twice",
            cited_entry_ids=item.entry_ids,
            cited_bank_line_ids=item.bank_line_ids,
            explanation=f"Reverse stale entry {entry.id} that never cleared the bank.",
            entries=(reversal,),
        )

    if item.kind == "bank_line_without_entry" and len(item.bank_line_ids) == 1:
        bank_line = bank_by_id.get(item.bank_line_ids[0])
        if bank_line is None or "SERVICE FEE" not in bank_line.description.upper():
            return None
        recording = Entry(
            id=f"MECH-{month:02d}-{index:02d}",
            date=bank_line.posted,
            memo=f"Mechanical entry for unrecorded bank fee {bank_line.id}",
            lines=(
                Line(Coding(OPERATING_CHECKING), item.cents),
                Line(Coding(BANK_FEE_ACCOUNT, MANAGEMENT_FUNCTION), -item.cents),
            ),
        )
        return ProposedCorrection(
            cause="not_recorded",
            cited_entry_ids=(),
            cited_bank_line_ids=item.bank_line_ids,
            explanation=f"Record unentered monthly service fee from bank line {bank_line.id}.",
            entries=(recording,),
        )

    return None


def solve_year_mechanically(fixture: YearFixture, *, months: Sequence[int] | None = None) -> tuple[ReplayVerdict, ...]:
    chosen_months = tuple(months) if months is not None else tuple(range(1, 13))
    verdicts: list[ReplayVerdict] = []
    for month in chosen_months:
        month_close = fixture.year_close.months[month - 1]
        submission = solve_month_mechanically(fixture.books_after_rules, month_close)
        verdicts.append(replay_month_submission(fixture, month, submission))
    return tuple(verdicts)


def evaluate_mechanical_baseline(
    *,
    split: str = "dev",
    seeds: Sequence[int] | None = None,
    months: Sequence[int] | None = None,
    case_loader: CaseLoader | None = None,
) -> tuple[ReplayVerdict, ...]:
    chosen_seeds = tuple(seeds) if seeds is not None else seeds_for_split(split)
    loader = case_loader or default_case_loader()
    verdicts: list[ReplayVerdict] = []
    for seed in chosen_seeds:
        verdicts.extend(solve_year_mechanically(loader(seed), months=months))
    return tuple(verdicts)
