"""Deterministic seed-split dataset builder for close-checker Inspect AI evaluation, exposing only accountant-permitted inputs with zero answer-key leakage."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

from inspect_ai.dataset import MemoryDataset, Sample

from close_checker.answer_key import ACCEPTED_CAUSES
from close_checker.books import BankLine, Books, entry_to_plain
from close_checker.close import MonthClose, YearClose, books_after_rules, close_year
from close_checker.findings import Finding, OpenItem
from close_checker.generator import Generated, generate
from close_checker.organisation import Organisation

DEV_SEEDS: tuple[int, ...] = tuple(range(0, 20))
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(1000, 1020))
SEALED_RESERVE_SEEDS: tuple[int, ...] = tuple(range(2000, 2020))

SPLIT_SEEDS: dict[str, tuple[int, ...]] = {
    "dev": DEV_SEEDS,
    "held_out": HELD_OUT_SEEDS,
    "sealed_reserve": SEALED_RESERVE_SEEDS,
}

RESPONSE_SCHEMA_DESCRIPTION = (
    '{"corrections": [{"cause": "<one of allowed causes>", "cited_entry_ids": ["JE-00001"], '
    '"cited_bank_line_ids": ["BL-00001"], "explanation": "<brief reason>", '
    '"entries": [{"date": "YYYY-MM-DD", "memo": "<description>", '
    '"lines": [{"account": "<account_id>", "function": "<function_or_null>", '
    '"award": "<award_id_or_null>", "budget_line": "<budget_line_or_null>", '
    '"net_debit_cents": 100}]}]}]}'
)

SYSTEM_PROMPT = "\n".join((
    "You are a nonprofit accountant completing one month of a fiscal-year close after automated accounting rules have already run.",
    "You receive the organisation's standing facts, the month's bank reconciliation status, every item the rules engine left open, the month's journal entries (including any RULE-* entries already posted), and the month's bank feed.",
    "Inspect both the rules_open_findings AND every journal entry memo in the month for unflagged coding or allowability errors.",
    "Accounting rules and policies to enforce:",
    "- All amounts are whole integer cents in net_debit_cents (positive = debit, negative = credit). Every proposed entry must balance to 0 cents.",
    "- Two net asset classes exist (with and without donor restrictions). Expenses are recorded without donor restrictions.",
    "- Cost-reimbursement awards (kind = cost_reimbursement): removing an expense from the award must also reverse its grant billing (credit grants_receivable, debit government_grant_revenue on that award).",
    "- Purpose-restricted awards (kind = purpose_restricted): removing an expense from the award must also reverse its restriction release (credit released_out_of_with_donor_restrictions, debit released_into_without_donor_restrictions on that award).",
    "- Federal awards (federal = true): alcoholic beverages (2 CFR 200.423, e.g. wine or beer in memos) and fundraising costs (2 CFR 200.442) are unallowable and must be moved off the award to general funds (award = null, budget_line = null) with billing reversed.",
    "- Purpose restrictions (ASU 2016-14): an expense may only be charged to an award whose program matches the true substance of the cost in its memo. Reclassify misallocated fundraising events/donor meals out of pantry grants to meals_and_events / fundraising (award = null) and reverse the release.",
    "- Bank open items: amount_differs_from_bank adjusts operating_checking and the offsetting expense account to the bank amount; entry_never_reached_bank reverses a duplicate unposted entry; bank_line_without_entry records an unrecorded bank service fee to bank_and_processing_fees (function = management) and operating_checking.",
    "- Date every proposed adjusting entry within the month being closed (use the original entry's date, the bank line's posted date, or month-end).",
    "- Citations are mandatory for credit: every correction must cite at least one existing entry ID in cited_entry_ids or bank line ID in cited_bank_line_ids for the error it fixes; omitting citations forfeits credit and is scored as a spurious correction.",
    "- Some months have zero remaining errors after rules ran. If nothing is wrong, return {\"corrections\": []}. Never alter valid entries.",
    f"- Allowed cause values: {', '.join(ACCEPTED_CAUSES)}.",
    f"- Return ONLY a single valid JSON object matching this exact schema: {RESPONSE_SCHEMA_DESCRIPTION}",
))


@dataclass(frozen=True)
class YearFixture:
    generated: Generated
    year_close: YearClose
    books_after_rules: Books
    baseline_close: YearClose


CaseLoader = Callable[[int], YearFixture]


def seeds_for_split(split: str, count: int | None = None) -> tuple[int, ...]:
    if split not in SPLIT_SEEDS:
        raise ValueError(f"unknown split '{split}'; expected one of {tuple(SPLIT_SEEDS)}")
    available = SPLIT_SEEDS[split]
    if count is None:
        return available
    if count < 0 or count > len(available):
        raise ValueError(f"count {count} out of bounds for split '{split}' (size {len(available)})")
    return available[:count]


def build_year_fixture(generated: Generated) -> YearFixture:
    year_close = close_year(generated.books)
    post_rules = books_after_rules(generated.books, year_close)
    return YearFixture(
        generated=generated,
        year_close=year_close,
        books_after_rules=post_rules,
        baseline_close=close_year(post_rules),
    )


@lru_cache(maxsize=64)
def load_generated_year(seed: int) -> YearFixture:
    return build_year_fixture(generate(seed))


def default_case_loader() -> CaseLoader:
    return load_generated_year


def _organisation_payload(organisation: Organisation) -> dict:
    return {
        "name": organisation.name,
        "fiscal_year": organisation.fiscal_year,
        "functions": list(organisation.functions),
        "accounts": [
            {"id": account.id, "number": account.number, "name": account.name, "kind": account.kind}
            for account in organisation.accounts
        ],
        "awards": [
            {
                "id": award.id,
                "name": award.name,
                "kind": award.kind,
                "amount_cents": award.amount_cents,
                "starts": award.starts.isoformat(),
                "ends": award.ends.isoformat(),
                "program": award.program,
                "budget": [{"budget_line": line, "budget_cents": cents} for line, cents in award.budget],
                "federal": award.federal,
                "usable_from": None if award.usable_from is None else award.usable_from.isoformat(),
            }
            for award in organisation.awards
        ],
        "shared_cost_accounts": list(organisation.shared_cost_accounts),
        "allocation_bases": [
            {
                "effective_from": basis.effective_from.isoformat(),
                "weight_by_function": {function: weight for function, weight in basis.weight_by_function},
            }
            for basis in organisation.allocation_bases
        ],
        "shared_cost_funding": [
            {
                "account": funding.account,
                "function": funding.function,
                "award": funding.award,
                "budget_line": funding.budget_line,
            }
            for funding in organisation.shared_cost_funding
        ],
        "accounts_unallowable_on_federal_awards": list(organisation.accounts_unallowable_on_federal_awards),
        "days_before_uncleared_is_stale": {method: days for method, days in organisation.days_before_uncleared_is_stale},
    }


def _open_item_payload(item: Finding | OpenItem) -> dict:
    if isinstance(item, OpenItem):
        return {
            "source": "bank_matching",
            "kind": item.kind,
            "month": item.month,
            "entry_ids": list(item.entry_ids),
            "bank_line_ids": list(item.bank_line_ids),
            "award": None,
            "cents": item.cents,
            "explanation": item.explanation,
        }
    return {
        "source": "accounting_rule",
        "kind": item.rule,
        "month": item.month,
        "entry_ids": list(item.entry_ids),
        "bank_line_ids": [],
        "award": item.award,
        "cents": item.cents,
        "explanation": item.explanation,
    }


def _bank_line_payload(line: BankLine) -> dict:
    return {
        "id": line.id,
        "posted": line.posted.isoformat(),
        "net_deposit_cents": line.net_deposit_cents,
        "description": line.description,
        "reference": line.reference,
    }


def build_month_payload(books_post_rules: Books, month_close: MonthClose) -> dict:
    month = month_close.month
    cited_entries = {entry_id for item in month_close.cannot_settle for entry_id in item.entry_ids}
    cited_bank_lines = {
        bank_line_id
        for item in month_close.cannot_settle
        if isinstance(item, OpenItem)
        for bank_line_id in item.bank_line_ids
    }
    month_entries = [
        entry_to_plain(entry)
        for entry in books_post_rules.entries
        if entry.date.month == month or entry.id in cited_entries
    ]
    month_bank_lines = [
        _bank_line_payload(line)
        for line in books_post_rules.bank_lines
        if line.posted.month == month or line.id in cited_bank_lines
    ]
    return {
        "fiscal_year": books_post_rules.organisation.fiscal_year,
        "month": month,
        "allowed_causes": list(ACCEPTED_CAUSES),
        "standing_facts": _organisation_payload(books_post_rules.organisation),
        "month_status": {
            "bank_lines_cleared": month_close.bank_lines_cleared,
            "outstanding_cents": month_close.outstanding_cents,
            "book_cash_cents": month_close.book_cash_cents,
            "bank_cents": month_close.bank_cents,
            "rules_settled_count": len(month_close.settled),
            "rules_open_count": len(month_close.cannot_settle),
        },
        "rules_open_findings": [_open_item_payload(item) for item in month_close.cannot_settle],
        "journal_entries": month_entries,
        "bank_lines": month_bank_lines,
    }


def build_month_sample(fixture: YearFixture, *, seed: int, month: int, split: str) -> Sample:
    if not 1 <= month <= 12:
        raise ValueError(f"month must be in 1..12, got {month}")
    month_close = fixture.year_close.months[month - 1]
    payload = build_month_payload(fixture.books_after_rules, month_close)
    return Sample(
        id=f"seed-{seed:04d}-m{month:02d}",
        input=json.dumps(payload, separators=(",", ":")),
        target=f"seed:{seed}:month:{month}",
        metadata={
            "seed": seed,
            "split": split,
            "month": month,
            "fiscal_year": fixture.books_after_rules.organisation.fiscal_year,
            "open_item_count": len(month_close.cannot_settle),
            "rules_settled_count": len(month_close.settled),
        },
    )


def build_dataset(
    split: str = "dev",
    *,
    seeds: Sequence[int] | None = None,
    months: Sequence[int] | None = None,
    case_loader: CaseLoader | None = None,
) -> MemoryDataset:
    chosen_seeds = tuple(seeds) if seeds is not None else seeds_for_split(split)
    chosen_months = tuple(months) if months is not None else tuple(range(1, 13))
    loader = case_loader or default_case_loader()
    samples: list[Sample] = []
    for seed in chosen_seeds:
        fixture = loader(seed)
        for month in chosen_months:
            samples.append(build_month_sample(fixture, seed=seed, month=month, split=split))
    return MemoryDataset(samples=samples, name=f"close-checker-{split}")
