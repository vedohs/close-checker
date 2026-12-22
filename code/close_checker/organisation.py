"""The nonprofit's standing facts that its books are checked against: chart of accounts, functions, awards with their terms, and the bases for sharing costs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from close_checker.ledger import Coding

OPERATING_CHECKING = "operating_checking"
GRANTS_RECEIVABLE = "grants_receivable"
NET_ASSETS_WITHOUT_DONOR_RESTRICTIONS = "net_assets_without_donor_restrictions"
CONTRIBUTIONS_WITHOUT_DONOR_RESTRICTIONS = "contributions_without_donor_restrictions"
CONTRIBUTIONS_WITH_DONOR_RESTRICTIONS = "contributions_with_donor_restrictions"
GOVERNMENT_GRANT_REVENUE = "government_grant_revenue"
RELEASED_INTO_WITHOUT_DONOR_RESTRICTIONS = "released_into_without_donor_restrictions"
RELEASED_OUT_OF_WITH_DONOR_RESTRICTIONS = "released_out_of_with_donor_restrictions"

COST_REIMBURSEMENT = "cost_reimbursement"
PURPOSE_RESTRICTED = "purpose_restricted"
TIME_RESTRICTED = "time_restricted"


@dataclass(frozen=True)
class Account:
    id: str
    number: str
    name: str
    kind: str


@dataclass(frozen=True)
class Award:
    id: str
    name: str
    kind: str
    amount_cents: int
    starts: date
    ends: date
    program: str | None = None
    budget: tuple[tuple[str, int], ...] = ()
    federal: bool = False
    usable_from: date | None = None

    def covers(self, on: date) -> bool:
        return self.starts <= on <= self.ends

    def budget_for(self, budget_line: str) -> int | None:
        return dict(self.budget).get(budget_line)


@dataclass(frozen=True)
class AllocationBasis:
    effective_from: date
    weight_by_function: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class SharedCostFunding:
    account: str
    function: str
    award: str
    budget_line: str


@dataclass(frozen=True)
class Organisation:
    name: str
    fiscal_year: int
    functions: tuple[str, ...]
    accounts: tuple[Account, ...]
    awards: tuple[Award, ...]
    shared_cost_accounts: tuple[str, ...]
    allocation_bases: tuple[AllocationBasis, ...]
    shared_cost_funding: tuple[SharedCostFunding, ...]
    accounts_unallowable_on_federal_awards: tuple[str, ...]
    days_before_uncleared_is_stale: tuple[tuple[str, int], ...]

    def award(self, award_id: str) -> Award:
        return next(award for award in self.awards if award.id == award_id)

    def is_expense(self, account_id: str) -> bool:
        return any(account.id == account_id and account.kind == "expense" for account in self.accounts)

    def basis_in_force(self, on: date) -> AllocationBasis:
        return max(
            (basis for basis in self.allocation_bases if basis.effective_from <= on),
            key=lambda basis: basis.effective_from,
        )

    def shared_cost_coding(self, account: str, function: str, on: date) -> Coding:
        for funding in self.shared_cost_funding:
            if (funding.account, funding.function) == (account, function) and self.award(funding.award).covers(on):
                return Coding(account, function, funding.award, funding.budget_line)
        return Coding(account, function)

    def stale_after_days(self, payment_method: str) -> int:
        return dict(self.days_before_uncleared_is_stale)[payment_method]
