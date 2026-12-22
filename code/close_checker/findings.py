"""What a close reports: findings a rule can prove, with a correcting entry where the remedy is exact, and open items it can only list."""

from __future__ import annotations

from dataclasses import dataclass

from close_checker.ledger import Entry


@dataclass(frozen=True)
class Finding:
    rule: str
    month: int
    entry_ids: tuple[str, ...]
    award: str | None
    cents: int
    explanation: str
    correction: Entry | None = None


@dataclass(frozen=True)
class OpenItem:
    kind: str
    month: int
    entry_ids: tuple[str, ...]
    bank_line_ids: tuple[str, ...]
    cents: int
    explanation: str
