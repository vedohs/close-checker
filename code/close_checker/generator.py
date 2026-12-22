"""Generates one synthetic nonprofit's year from a seed: the books as recorded, the clean books they should have been, and the answer key."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace

from close_checker.answer_key import AnswerKey, SeededError
from close_checker.award_accounting import month_end_entries
from close_checker.books import Books
from close_checker.ledger import Entry, adjusting_entries
from close_checker.seeded_errors import SETTLED, PlannedError, apply_errors, plan_errors
from close_checker.year_of_activity import YearOfActivity, build_year, reimburse_city_as_billed


@dataclass(frozen=True)
class Generated:
    books: Books
    clean_books: Books
    answer_key: AnswerKey


def generate(seed: int, only_errors: Collection[str] | None = None) -> Generated:
    year = build_year(seed)
    planned, _ = plan_errors(year, seed)
    seeded = [error for error in planned if only_errors is None or error.id in only_errors]
    unsettled = [error for error in seeded if error.rules_outcome != SETTLED]
    year = reimburse_city_as_billed(year, apply_errors(year.entries, unsettled))
    clean_entries, _ = _finished_journal(year, year.entries)
    recorded_entries, id_of_key = _finished_journal(year, apply_errors(year.entries, seeded))
    errors = tuple(_seeded_error(year, error, clean_entries, id_of_key) for error in seeded)
    affected_months = {month for error in errors for month in error.months_affected}
    clean_months = tuple(sorted(set(range(1, 13)) - affected_months))
    answer_key = AnswerKey(seed, clean_months, errors)
    return Generated(
        books=Books(year.organisation, recorded_entries, year.bank_lines, year.opening_bank_balance_cents),
        clean_books=Books(year.organisation, clean_entries, year.bank_lines, year.opening_bank_balance_cents),
        answer_key=answer_key,
    )


def _finished_journal(year: YearOfActivity, entries_by_key: Mapping[str, Entry]) -> tuple[tuple[Entry, ...], dict[str, str]]:
    entries = list(entries_by_key.values())
    for month in range(1, 13):
        entries.extend(month_end_entries(year.organisation, entries_by_key.values(), month))
    in_order = sorted(entries, key=lambda entry: (entry.date, entry.payment is None, entry.id))
    id_of_key = {entry.id: f"JE-{position:05d}" for position, entry in enumerate(in_order, start=1)}
    return tuple(replace(entry, id=id_of_key[entry.id]) for entry in in_order), id_of_key


def _seeded_error(year: YearOfActivity, error: PlannedError, clean_entries: tuple[Entry, ...], id_of_key: Mapping[str, str]) -> SeededError:
    with_this_error_alone, _ = _finished_journal(year, apply_errors(year.entries, [error]))
    correction = adjusting_entries(
        with_this_error_alone, clean_entries, year.organisation.fiscal_year, f"{error.id}-FIX", f"Correction: {error.what_happened}",
    )
    return SeededError(
        id=error.id,
        kind=error.kind,
        variant=error.variant,
        month=error.month,
        months_affected=tuple(entry.date.month for entry in correction),
        entry_ids=tuple(id_of_key[key] for key in error.evidence_keys),
        bank_line_ids=tuple(year.bank_line_id_of[movement] for movement in error.bank_movements),
        what_happened=error.what_happened,
        accepted_causes=error.accepted_causes,
        rules_outcome=error.rules_outcome,
        correction=correction,
    )
