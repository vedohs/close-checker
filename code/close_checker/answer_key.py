"""The answer key for one generated year: each seeded error, where it shows, the causes accepted for it, and the entries that correct it."""

from __future__ import annotations

import json
from dataclasses import dataclass

from close_checker.books import entry_from_plain, entry_to_plain
from close_checker.ledger import Entry

ACCEPTED_CAUSES = (
    "amount_keyed_wrong",
    "entered_twice",
    "not_recorded",
    "wrong_award",
    "outside_award_purpose",
    "unallowable_cost",
    "released_before_restriction_met",
    "over_budget_line",
    "outside_award_period",
    "allocation_basis_not_followed",
)


@dataclass(frozen=True)
class SeededError:
    id: str
    kind: str
    variant: str | None
    month: int
    months_affected: tuple[int, ...]
    entry_ids: tuple[str, ...]
    bank_line_ids: tuple[str, ...]
    what_happened: str
    accepted_causes: tuple[str, ...]
    rules_outcome: str
    correction: tuple[Entry, ...]


@dataclass(frozen=True)
class AnswerKey:
    seed: int
    clean_months: tuple[int, ...]
    errors: tuple[SeededError, ...]


def answer_key_to_json(key: AnswerKey) -> str:
    return json.dumps(
        {
            "seed": key.seed,
            "clean_months": list(key.clean_months),
            "errors": [
                {
                    "id": error.id,
                    "kind": error.kind,
                    "variant": error.variant,
                    "month": error.month,
                    "months_affected": list(error.months_affected),
                    "entry_ids": list(error.entry_ids),
                    "bank_line_ids": list(error.bank_line_ids),
                    "what_happened": error.what_happened,
                    "accepted_causes": list(error.accepted_causes),
                    "rules_outcome": error.rules_outcome,
                    "correction": [entry_to_plain(entry) for entry in error.correction],
                }
                for error in key.errors
            ],
        },
        indent=1,
    )


def answer_key_from_json(text: str) -> AnswerKey:
    plain = json.loads(text)
    return AnswerKey(
        seed=plain["seed"],
        clean_months=tuple(plain["clean_months"]),
        errors=tuple(
            SeededError(
                id=error["id"],
                kind=error["kind"],
                variant=error["variant"],
                month=error["month"],
                months_affected=tuple(error["months_affected"]),
                entry_ids=tuple(error["entry_ids"]),
                bank_line_ids=tuple(error["bank_line_ids"]),
                what_happened=error["what_happened"],
                accepted_causes=tuple(error["accepted_causes"]),
                rules_outcome=error["rules_outcome"],
                correction=tuple(entry_from_plain(entry) for entry in error["correction"]),
            )
            for error in plain["errors"]
        ),
    )
