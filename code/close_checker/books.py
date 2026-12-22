"""One organisation's books as a close reads them: its standing facts, its journal and the bank's feed, saved to and loaded from JSON."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date

from close_checker.ledger import Coding, Entry, Line, Payment
from close_checker.organisation import Account, AllocationBasis, Award, Organisation, SharedCostFunding


@dataclass(frozen=True)
class BankLine:
    id: str
    posted: date
    net_deposit_cents: int
    description: str
    reference: str | None = None


@dataclass(frozen=True)
class Books:
    organisation: Organisation
    entries: tuple[Entry, ...]
    bank_lines: tuple[BankLine, ...]
    opening_bank_balance_cents: int


def entry_to_plain(entry: Entry) -> dict:
    return {
        "id": entry.id,
        "date": entry.date.isoformat(),
        "memo": entry.memo,
        "payment": None if entry.payment is None else {
            "method": entry.payment.method,
            "reference": entry.payment.reference,
            "batch": entry.payment.batch,
        },
        "lines": [
            {
                "account": line.coding.account,
                "function": line.coding.function,
                "award": line.coding.award,
                "budget_line": line.coding.budget_line,
                "net_debit_cents": line.net_debit_cents,
            }
            for line in entry.lines
        ],
    }


def entry_from_plain(plain: dict) -> Entry:
    payment = plain["payment"]
    return Entry(
        id=plain["id"],
        date=date.fromisoformat(plain["date"]),
        memo=plain["memo"],
        payment=None if payment is None else Payment(payment["method"], payment["reference"], payment["batch"]),
        lines=tuple(
            Line(Coding(line["account"], line["function"], line["award"], line["budget_line"]), line["net_debit_cents"])
            for line in plain["lines"]
        ),
    )


def _organisation_to_plain(organisation: Organisation) -> dict:
    return {
        "name": organisation.name,
        "fiscal_year": organisation.fiscal_year,
        "functions": list(organisation.functions),
        "accounts": [vars(account) for account in organisation.accounts],
        "awards": [
            {
                "id": award.id,
                "name": award.name,
                "kind": award.kind,
                "amount_cents": award.amount_cents,
                "starts": award.starts.isoformat(),
                "ends": award.ends.isoformat(),
                "program": award.program,
                "budget": [list(line) for line in award.budget],
                "federal": award.federal,
                "usable_from": None if award.usable_from is None else award.usable_from.isoformat(),
            }
            for award in organisation.awards
        ],
        "shared_cost_accounts": list(organisation.shared_cost_accounts),
        "allocation_bases": [
            {"effective_from": basis.effective_from.isoformat(), "weight_by_function": [list(pair) for pair in basis.weight_by_function]}
            for basis in organisation.allocation_bases
        ],
        "shared_cost_funding": [vars(funding) for funding in organisation.shared_cost_funding],
        "accounts_unallowable_on_federal_awards": list(organisation.accounts_unallowable_on_federal_awards),
        "days_before_uncleared_is_stale": [list(pair) for pair in organisation.days_before_uncleared_is_stale],
    }


def _organisation_from_plain(plain: dict) -> Organisation:
    return Organisation(
        name=plain["name"],
        fiscal_year=plain["fiscal_year"],
        functions=tuple(plain["functions"]),
        accounts=tuple(Account(**account) for account in plain["accounts"]),
        awards=tuple(
            Award(
                id=award["id"],
                name=award["name"],
                kind=award["kind"],
                amount_cents=award["amount_cents"],
                starts=date.fromisoformat(award["starts"]),
                ends=date.fromisoformat(award["ends"]),
                program=award["program"],
                budget=tuple((line, cents) for line, cents in award["budget"]),
                federal=award["federal"],
                usable_from=None if award["usable_from"] is None else date.fromisoformat(award["usable_from"]),
            )
            for award in plain["awards"]
        ),
        shared_cost_accounts=tuple(plain["shared_cost_accounts"]),
        allocation_bases=tuple(
            AllocationBasis(date.fromisoformat(basis["effective_from"]), tuple((function, weight) for function, weight in basis["weight_by_function"]))
            for basis in plain["allocation_bases"]
        ),
        shared_cost_funding=tuple(SharedCostFunding(**funding) for funding in plain["shared_cost_funding"]),
        accounts_unallowable_on_federal_awards=tuple(plain["accounts_unallowable_on_federal_awards"]),
        days_before_uncleared_is_stale=tuple((method, days) for method, days in plain["days_before_uncleared_is_stale"]),
    )


def books_to_json(books: Books) -> str:
    return json.dumps(
        {
            "organisation": _organisation_to_plain(books.organisation),
            "opening_bank_balance_cents": books.opening_bank_balance_cents,
            "entries": [entry_to_plain(entry) for entry in books.entries],
            "bank_lines": [
                {
                    "id": line.id,
                    "posted": line.posted.isoformat(),
                    "net_deposit_cents": line.net_deposit_cents,
                    "description": line.description,
                    "reference": line.reference,
                }
                for line in books.bank_lines
            ],
        },
        indent=1,
    )


def books_from_json(text: str) -> Books:
    plain = json.loads(text)
    return Books(
        organisation=_organisation_from_plain(plain["organisation"]),
        opening_bank_balance_cents=plain["opening_bank_balance_cents"],
        entries=tuple(entry_from_plain(entry) for entry in plain["entries"]),
        bank_lines=tuple(
            BankLine(line["id"], date.fromisoformat(line["posted"]), line["net_deposit_cents"], line["description"], line["reference"])
            for line in plain["bank_lines"]
        ),
    )
