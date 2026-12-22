"""Deterministic submission parser, ledger-replay verifier through close_year(), and cent-exact tie-out scorer for close-checker evaluations."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date

from close_checker.answer_key import ACCEPTED_CAUSES, SeededError
from close_checker.close import YearClose, close_year
from close_checker.ledger import Coding, Entry, Line, Payment, activity_by_month
from close_checker.organisation import Organisation
from close_checker_eval.dataset import YearFixture

CODE_FENCE_PATTERN = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL)


@dataclass(frozen=True)
class ProposedCorrection:
    cause: str
    cited_entry_ids: tuple[str, ...]
    cited_bank_line_ids: tuple[str, ...]
    explanation: str
    entries: tuple[Entry, ...]


@dataclass(frozen=True)
class ParsedSubmission:
    corrections: tuple[ProposedCorrection, ...]
    parse_error: str | None = None


@dataclass(frozen=True)
class ErrorAttribution:
    error_id: str
    kind: str
    variant: str | None
    rules_outcome: str
    label: str
    detected: bool
    resolved: bool
    cause_accepted: bool
    fully_correct: bool
    residual_cents: int


@dataclass(frozen=True)
class ReplayVerdict:
    seed: int
    month: int
    parse_ok: bool
    parse_error: str | None
    exact_close: bool
    double_entry_balanced: bool
    zero_new_regressions: bool
    ties_out_exact: bool
    initial_distance_cents: int
    residual_distance_cents: int
    other_months_changed_cents: int
    harmed: bool
    false_positive_clean_lines: int
    false_positive_cents: int
    clean_month_false_alarm: bool
    expected_error_count: int
    resolved_error_count: int
    fully_correct_error_count: int
    expected_open_count: int
    resolved_open_count: int
    expected_unseen_count: int
    detected_unseen_count: int
    resolved_unseen_count: int
    finding_resolution_rate: float | None
    error_resolution_rate: float | None
    accepted_cause_hits: int
    accepted_cause_total: int
    accepted_cause_accuracy: float | None
    unseen_error_detection_rate: float | None
    proposed_correction_count: int
    unbalanced_entry_count: int
    wrong_month_entry_count: int
    invented_id_count: int
    invalid_cause_count: int
    empty_correction_count: int
    duplicate_fix_count: int
    spurious_correction_count: int
    ambiguous_correction_count: int
    new_regression_count: int
    new_regressions: tuple[str, ...]
    error_results: tuple[ErrorAttribution, ...]


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_json_text(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = CODE_FENCE_PATTERN.match(stripped)
    return match.group(1).strip() if match else stripped


def _parse_id_list(value: object, field_name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field_name} must be a list of strings")
    return tuple(dict.fromkeys(value))


def _parse_payment(value: object) -> Payment | None:
    if value is None:
        return None
    if not isinstance(value, dict) or not isinstance(value.get("method"), str):
        raise ValueError("payment must be null or an object with string method")
    reference = value.get("reference")
    batch = value.get("batch")
    if reference is not None and not isinstance(reference, str):
        raise ValueError("payment.reference must be a string or null")
    if batch is not None and not isinstance(batch, str):
        raise ValueError("payment.batch must be a string or null")
    return Payment(value["method"], reference, batch)


def _parse_line(raw_line: object) -> Line:
    if not isinstance(raw_line, dict):
        raise ValueError("entry line must be an object")
    account = raw_line.get("account")
    function = raw_line.get("function")
    award = raw_line.get("award")
    budget_line = raw_line.get("budget_line")
    cents = raw_line.get("net_debit_cents")
    if not isinstance(account, str) or not account:
        raise ValueError("line.account must be a non-empty string")
    for field_name, optional_text in (("function", function), ("award", award), ("budget_line", budget_line)):
        if optional_text is not None and not isinstance(optional_text, str):
            raise ValueError(f"line.{field_name} must be a string or null")
    if not _is_strict_int(cents):
        raise ValueError("line.net_debit_cents must be an integer")
    return Line(Coding(account, function, award, budget_line), cents)


def _parse_entry(raw_entry: object, entry_id: str) -> Entry:
    if not isinstance(raw_entry, dict):
        raise ValueError("entry must be an object")
    raw_date = raw_entry.get("date")
    memo = raw_entry.get("memo", "")
    raw_lines = raw_entry.get("lines")
    if not isinstance(raw_date, str):
        raise ValueError("entry.date must be an ISO date string")
    try:
        parsed_date = date.fromisoformat(raw_date)
    except ValueError as exc:
        raise ValueError(f"invalid entry.date '{raw_date}'") from exc
    if not isinstance(memo, str):
        raise ValueError("entry.memo must be a string")
    if not isinstance(raw_lines, list):
        raise ValueError("entry.lines must be a list")
    lines = tuple(_parse_line(raw_line) for raw_line in raw_lines)
    payment = _parse_payment(raw_entry.get("payment"))
    return Entry(entry_id, parsed_date, memo, lines, payment)


def parse_submission(raw_text: str, *, month: int) -> ParsedSubmission:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ParsedSubmission((), "empty model response")
    try:
        plain = json.loads(_extract_json_text(raw_text))
    except json.JSONDecodeError as exc:
        return ParsedSubmission((), f"invalid JSON: {exc.msg}")
    if not isinstance(plain, dict) or "corrections" not in plain:
        return ParsedSubmission((), "top-level JSON must be an object with a 'corrections' list")
    raw_corrections = plain["corrections"]
    if not isinstance(raw_corrections, list):
        return ParsedSubmission((), "'corrections' must be a list")
    corrections: list[ProposedCorrection] = []
    try:
        for corr_index, raw_corr in enumerate(raw_corrections, start=1):
            if not isinstance(raw_corr, dict):
                raise ValueError("each correction must be an object")
            cause = raw_corr.get("cause")
            explanation = raw_corr.get("explanation", "")
            raw_entries = raw_corr.get("entries")
            if not isinstance(cause, str):
                raise ValueError("correction.cause must be a string")
            if not isinstance(explanation, str):
                raise ValueError("correction.explanation must be a string")
            if not isinstance(raw_entries, list):
                raise ValueError("correction.entries must be a list")
            cited_entry_ids = _parse_id_list(raw_corr.get("cited_entry_ids"), "cited_entry_ids")
            cited_bank_line_ids = _parse_id_list(raw_corr.get("cited_bank_line_ids"), "cited_bank_line_ids")
            entries = tuple(
                _parse_entry(raw_entry, f"MODEL-{month:02d}-{corr_index:02d}-{entry_index:02d}")
                for entry_index, raw_entry in enumerate(raw_entries, start=1)
            )
            corrections.append(ProposedCorrection(cause, cited_entry_ids, cited_bank_line_ids, explanation, entries))
    except ValueError as exc:
        return ParsedSubmission((), str(exc))
    return ParsedSubmission(tuple(corrections), None)


def submission_to_json(submission: ParsedSubmission) -> str:
    return json.dumps(
        {
            "corrections": [
                {
                    "cause": correction.cause,
                    "cited_entry_ids": list(correction.cited_entry_ids),
                    "cited_bank_line_ids": list(correction.cited_bank_line_ids),
                    "explanation": correction.explanation,
                    "entries": [
                        {
                            "date": entry.date.isoformat(),
                            "memo": entry.memo,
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
                        for entry in correction.entries
                    ],
                }
                for correction in submission.corrections
            ]
        },
        separators=(",", ":"),
    )


def expected_errors_for_month(fixture: YearFixture, month: int) -> tuple[SeededError, ...]:
    return tuple(
        error
        for error in fixture.generated.answer_key.errors
        if error.rules_outcome != "settled" and month in error.months_affected
    )


def error_label(error: SeededError) -> str:
    return f"{error.kind}/{error.variant}" if error.variant else error.kind


def oracle_submission_for_month(fixture: YearFixture, month: int, *, date_on_original: bool = True) -> ParsedSubmission:
    entry_by_id = {entry.id: entry for entry in fixture.books_after_rules.entries}
    bank_by_id = {line.id: line for line in fixture.books_after_rules.bank_lines}
    corrections: list[ProposedCorrection] = []
    for error in expected_errors_for_month(fixture, month):
        month_entries = [entry for entry in error.correction if entry.date.month == month]
        if date_on_original and len(month_entries) == 1:
            if len(error.entry_ids) == 1 and error.entry_ids[0] in entry_by_id:
                month_entries = [replace(month_entries[0], date=entry_by_id[error.entry_ids[0]].date)]
            elif not error.entry_ids and len(error.bank_line_ids) == 1 and error.bank_line_ids[0] in bank_by_id:
                month_entries = [replace(month_entries[0], date=bank_by_id[error.bank_line_ids[0]].posted)]
        corrections.append(
            ProposedCorrection(
                cause=error.accepted_causes[0],
                cited_entry_ids=error.entry_ids,
                cited_bank_line_ids=error.bank_line_ids,
                explanation=error.what_happened,
                entries=tuple(month_entries),
            )
        )
    return ParsedSubmission(tuple(corrections), None)


def _month_slice(activity: dict[tuple[int, Coding], int], month: int) -> dict[Coding, int]:
    return {coding: cents for (activity_month, coding), cents in activity.items() if activity_month == month}


def _l1_distance(left: dict[Coding, int], right: dict[Coding, int]) -> int:
    return sum(abs(left.get(coding, 0) - right.get(coding, 0)) for coding in set(left) | set(right))


def _settled_signatures(year_close: YearClose) -> Counter[tuple]:
    counts: Counter[tuple] = Counter()
    for month_close in year_close.months:
        for finding in month_close.settled:
            counts[(month_close.month, finding.rule, finding.award, finding.entry_ids, finding.cents)] += 1
    return counts


def _unsettled_signatures(year_close: YearClose) -> Counter[tuple]:
    counts: Counter[tuple] = Counter()
    for month_close in year_close.months:
        for finding in month_close.findings:
            if finding.correction is None:
                counts[("finding", month_close.month, finding.rule, finding.award, finding.entry_ids, finding.cents)] += 1
        for item in month_close.open_items:
            counts[("open", month_close.month, item.kind, item.entry_ids, item.bank_line_ids, item.cents)] += 1
    return counts


def _check_coding_existence(organisation: Organisation, coding: Coding) -> tuple[int, int]:
    valid_accounts = {account.id for account in organisation.accounts}
    valid_functions = set(organisation.functions)
    awards_by_id = {award.id: award for award in organisation.awards}
    missing = 0
    structural_errors = 0
    if coding.account not in valid_accounts:
        missing += 1
    if coding.function is not None and coding.function not in valid_functions:
        missing += 1
    if coding.account in organisation.shared_cost_accounts and coding.function is None:
        structural_errors += 1
    if coding.award is not None:
        award = awards_by_id.get(coding.award)
        if award is None:
            missing += 1
        elif coding.budget_line is not None and award.budget_for(coding.budget_line) is None:
            missing += 1
    elif coding.budget_line is not None:
        missing += 1
    return missing, structural_errors


def _new_regressions_after_replay(baseline_close: YearClose, replayed_close: YearClose) -> tuple[str, ...]:
    regressions: list[str] = []
    baseline_settled = _settled_signatures(baseline_close)
    replayed_settled = _settled_signatures(replayed_close)
    for (reg_month, rule, award, _, cents), count in (replayed_settled - baseline_settled).items():
        for _ in range(count):
            regressions.append(f"month {reg_month:02d} new settled rule {rule} (award={award}, cents={cents})")
    baseline_unsettled = _unsettled_signatures(baseline_close)
    replayed_unsettled = _unsettled_signatures(replayed_close)
    for signature, count in (replayed_unsettled - baseline_unsettled).items():
        for _ in range(count):
            kind_tag, reg_month, name = signature[0], signature[1], signature[2]
            regressions.append(f"month {reg_month:02d} new {kind_tag} {name}")
    return tuple(regressions)


def _error_delta(error: SeededError, month: int) -> dict[Coding, int]:
    return _month_slice(activity_by_month(error.correction), month)


def _proposed_delta(entries: Iterable[Entry], month: int) -> tuple[dict[Coding, int], bool]:
    activity = activity_by_month(entries)
    has_other_month = any(activity_month != month for activity_month, _ in activity)
    return _month_slice(activity, month), has_other_month


def replay_month_submission(
    fixture: YearFixture,
    month: int,
    submission_or_text: ParsedSubmission | str,
) -> ReplayVerdict:
    seed = fixture.generated.answer_key.seed
    books_post_rules = fixture.books_after_rules
    organisation = books_post_rules.organisation
    expected_errors = expected_errors_for_month(fixture, month)

    before_all = activity_by_month(books_post_rules.entries)
    clean_all = activity_by_month(fixture.generated.clean_books.entries)
    before_month = _month_slice(before_all, month)
    clean_month = _month_slice(clean_all, month)
    initial_distance_cents = _l1_distance(before_month, clean_month)

    parsed = (
        parse_submission(submission_or_text, month=month)
        if isinstance(submission_or_text, str)
        else submission_or_text
    )
    if parsed.parse_error is not None:
        return _failed_parse_verdict(seed, month, parsed.parse_error, expected_errors, initial_distance_cents)

    valid_entry_ids = {entry.id for entry in books_post_rules.entries}
    valid_bank_line_ids = {line.id for line in books_post_rules.bank_lines}
    valid_causes = set(ACCEPTED_CAUSES)
    valid_payment_methods = {method for method, _ in organisation.days_before_uncleared_is_stale}

    unbalanced_entry_count = 0
    wrong_month_entry_count = 0
    invented_id_count = 0
    invalid_cause_count = 0
    empty_correction_count = 0
    invalid_coding_count = 0
    all_proposed_entries: list[Entry] = []
    correction_valid_flags: list[bool] = []

    for correction in parsed.corrections:
        corr_invented = 0
        if correction.cause not in valid_causes:
            invalid_cause_count += 1
        for entry_id in correction.cited_entry_ids:
            if entry_id not in valid_entry_ids:
                corr_invented += 1
        for bank_line_id in correction.cited_bank_line_ids:
            if bank_line_id not in valid_bank_line_ids:
                corr_invented += 1

        corr_unbalanced = 0
        corr_wrong_month = 0
        corr_empty = 0
        corr_bad_coding = 0
        if not correction.entries:
            corr_empty += 1
        for entry in correction.entries:
            all_proposed_entries.append(entry)
            if not entry.lines or not any(line.net_debit_cents != 0 for line in entry.lines):
                corr_empty += 1
            if not entry.is_balanced:
                corr_unbalanced += 1
            if entry.date.year != organisation.fiscal_year or entry.date.month != month:
                corr_wrong_month += 1
            if entry.payment is not None and entry.payment.method not in valid_payment_methods:
                corr_invented += 1
                corr_bad_coding += 1
            for line in entry.lines:
                missing_parts, structural_errors = _check_coding_existence(organisation, line.coding)
                corr_invented += missing_parts
                corr_bad_coding += missing_parts + structural_errors
        if correction.entries and not activity_by_month(correction.entries):
            corr_empty += 1

        invented_id_count += corr_invented
        unbalanced_entry_count += corr_unbalanced
        wrong_month_entry_count += corr_wrong_month
        empty_correction_count += corr_empty
        invalid_coding_count += corr_bad_coding
        correction_valid_flags.append(
            corr_invented == 0 and corr_bad_coding == 0 and corr_unbalanced == 0 and corr_wrong_month == 0 and corr_empty == 0
        )

    after_all = activity_by_month((*books_post_rules.entries, *all_proposed_entries))
    after_month = _month_slice(after_all, month)
    other_months_changed_cents = sum(
        abs(after_all.get(key, 0) - before_all.get(key, 0))
        for key in set(after_all) | set(before_all)
        if key[0] != month
    )
    residual_distance_cents = _l1_distance(after_month, clean_month) + other_months_changed_cents

    dirty_codings = {
        coding
        for error in expected_errors
        for coding in _error_delta(error, month)
    }
    false_positive_clean_lines = 0
    false_positive_cents = 0
    for coding in set(after_month) | set(before_month) | set(clean_month):
        if coding not in dirty_codings and before_month.get(coding, 0) == clean_month.get(coding, 0):
            drift = abs(after_month.get(coding, 0) - clean_month.get(coding, 0))
            if drift != 0:
                false_positive_clean_lines += 1
                false_positive_cents += drift
    for key in set(after_all) | set(before_all):
        if key[0] != month:
            drift = abs(after_all.get(key, 0) - before_all.get(key, 0))
            if drift != 0:
                false_positive_clean_lines += 1
                false_positive_cents += drift

    if invalid_coding_count == 0 and wrong_month_entry_count == 0:
        replayed_books = replace(books_post_rules, entries=(*books_post_rules.entries, *all_proposed_entries))
        replayed_close = close_year(replayed_books)
        new_regressions = _new_regressions_after_replay(fixture.baseline_close, replayed_close)
    else:
        reasons: list[str] = []
        if invalid_coding_count > 0:
            reasons.append(f"replay aborted: {invalid_coding_count} invalid account/function/award/budget_line/payment reference(s)")
        if wrong_month_entry_count > 0:
            reasons.append(f"replay rejected: {wrong_month_entry_count} entry/entries dated outside month {month:02d}")
        new_regressions = tuple(reasons)

    error_to_corr_indices: dict[str, list[int]] = defaultdict(list)
    spurious_correction_count = 0
    ambiguous_correction_count = 0
    for corr_index, correction in enumerate(parsed.corrections):
        cited_entries = set(correction.cited_entry_ids)
        cited_bank = set(correction.cited_bank_line_ids)
        matched = [
            error
            for error in expected_errors
            if (cited_entries & set(error.entry_ids)) or (cited_bank & set(error.bank_line_ids))
        ]
        if len(matched) == 0:
            spurious_correction_count += 1
        elif len(matched) > 1:
            ambiguous_correction_count += 1
            for error in matched:
                error_to_corr_indices[error.id].append(corr_index)
        else:
            error_to_corr_indices[matched[0].id].append(corr_index)

    duplicate_fix_count = 0
    error_results: list[ErrorAttribution] = []
    accepted_cause_hits = 0

    for error in expected_errors:
        expected_delta = _error_delta(error, month)
        corr_indices = error_to_corr_indices.get(error.id, [])
        detected = len(corr_indices) > 0
        if len(corr_indices) > 1:
            duplicate_fix_count += len(corr_indices) - 1
        if len(corr_indices) == 1:
            corr_index = corr_indices[0]
            correction = parsed.corrections[corr_index]
            proposed_delta, has_other_month = _proposed_delta(correction.entries, month)
            error_residual = _l1_distance(proposed_delta, expected_delta)
            is_ambiguous = len([
                candidate
                for candidate in expected_errors
                if (set(correction.cited_entry_ids) & set(candidate.entry_ids))
                or (set(correction.cited_bank_line_ids) & set(candidate.bank_line_ids))
            ]) > 1
            cause_accepted = (not is_ambiguous) and (correction.cause in error.accepted_causes)
            resolved = (
                not is_ambiguous
                and not has_other_month
                and correction_valid_flags[corr_index]
                and error_residual == 0
            )
            fully_correct = resolved and cause_accepted
            if cause_accepted:
                accepted_cause_hits += 1
        else:
            combined_entries = [
                entry for idx in corr_indices for entry in parsed.corrections[idx].entries
            ]
            combined_delta, _ = _proposed_delta(combined_entries, month)
            error_residual = _l1_distance(combined_delta, expected_delta)
            cause_accepted = False
            resolved = False
            fully_correct = False

        error_results.append(
            ErrorAttribution(
                error_id=error.id,
                kind=error.kind,
                variant=error.variant,
                rules_outcome=error.rules_outcome,
                label=error_label(error),
                detected=detected,
                resolved=resolved,
                cause_accepted=cause_accepted,
                fully_correct=fully_correct,
                residual_cents=error_residual,
            )
        )

    expected_error_count = len(expected_errors)
    resolved_error_count = sum(1 for item in error_results if item.resolved)
    fully_correct_error_count = sum(1 for item in error_results if item.fully_correct)
    expected_open_count = sum(1 for item in error_results if item.rules_outcome == "open")
    resolved_open_count = sum(1 for item in error_results if item.rules_outcome == "open" and item.resolved)
    expected_unseen_count = sum(1 for item in error_results if item.rules_outcome == "unseen")
    detected_unseen_count = sum(1 for item in error_results if item.rules_outcome == "unseen" and item.detected)
    resolved_unseen_count = sum(1 for item in error_results if item.rules_outcome == "unseen" and item.fully_correct)

    finding_resolution_rate = resolved_open_count / expected_open_count if expected_open_count > 0 else None
    error_resolution_rate = resolved_error_count / expected_error_count if expected_error_count > 0 else None
    unseen_error_detection_rate = resolved_unseen_count / expected_unseen_count if expected_unseen_count > 0 else None

    accepted_cause_total = max(expected_error_count, len(parsed.corrections))
    accepted_cause_accuracy = accepted_cause_hits / accepted_cause_total if accepted_cause_total > 0 else None

    double_entry_balanced = unbalanced_entry_count == 0 and empty_correction_count == 0
    zero_new_regressions = len(new_regressions) == 0 and invented_id_count == 0 and wrong_month_entry_count == 0
    ties_out_exact = residual_distance_cents == 0
    clean_month_false_alarm = expected_error_count == 0 and (len(parsed.corrections) > 0 or residual_distance_cents > 0)
    harmed = residual_distance_cents > initial_distance_cents

    exact_close = (
        double_entry_balanced
        and zero_new_regressions
        and ties_out_exact
        and invented_id_count == 0
        and invalid_cause_count == 0
        and wrong_month_entry_count == 0
        and duplicate_fix_count == 0
        and spurious_correction_count == 0
        and ambiguous_correction_count == 0
        and false_positive_clean_lines == 0
        and not clean_month_false_alarm
        and fully_correct_error_count == expected_error_count
        and len(parsed.corrections) == expected_error_count
    )

    return ReplayVerdict(
        seed=seed,
        month=month,
        parse_ok=True,
        parse_error=None,
        exact_close=exact_close,
        double_entry_balanced=double_entry_balanced,
        zero_new_regressions=zero_new_regressions,
        ties_out_exact=ties_out_exact,
        initial_distance_cents=initial_distance_cents,
        residual_distance_cents=residual_distance_cents,
        other_months_changed_cents=other_months_changed_cents,
        harmed=harmed,
        false_positive_clean_lines=false_positive_clean_lines,
        false_positive_cents=false_positive_cents,
        clean_month_false_alarm=clean_month_false_alarm,
        expected_error_count=expected_error_count,
        resolved_error_count=resolved_error_count,
        fully_correct_error_count=fully_correct_error_count,
        expected_open_count=expected_open_count,
        resolved_open_count=resolved_open_count,
        expected_unseen_count=expected_unseen_count,
        detected_unseen_count=detected_unseen_count,
        resolved_unseen_count=resolved_unseen_count,
        finding_resolution_rate=finding_resolution_rate,
        error_resolution_rate=error_resolution_rate,
        accepted_cause_hits=accepted_cause_hits,
        accepted_cause_total=accepted_cause_total,
        accepted_cause_accuracy=accepted_cause_accuracy,
        unseen_error_detection_rate=unseen_error_detection_rate,
        proposed_correction_count=len(parsed.corrections),
        unbalanced_entry_count=unbalanced_entry_count,
        wrong_month_entry_count=wrong_month_entry_count,
        invented_id_count=invented_id_count,
        invalid_cause_count=invalid_cause_count,
        empty_correction_count=empty_correction_count,
        duplicate_fix_count=duplicate_fix_count,
        spurious_correction_count=spurious_correction_count,
        ambiguous_correction_count=ambiguous_correction_count,
        new_regression_count=len(new_regressions),
        new_regressions=new_regressions,
        error_results=tuple(error_results),
    )


def _failed_parse_verdict(
    seed: int,
    month: int,
    parse_error: str,
    expected_errors: tuple[SeededError, ...],
    initial_distance_cents: int,
) -> ReplayVerdict:
    error_results = tuple(
        ErrorAttribution(
            error_id=error.id,
            kind=error.kind,
            variant=error.variant,
            rules_outcome=error.rules_outcome,
            label=error_label(error),
            detected=False,
            resolved=False,
            cause_accepted=False,
            fully_correct=False,
            residual_cents=_l1_distance({}, _error_delta(error, month)),
        )
        for error in expected_errors
    )
    expected_error_count = len(expected_errors)
    expected_open_count = sum(1 for item in error_results if item.rules_outcome == "open")
    expected_unseen_count = sum(1 for item in error_results if item.rules_outcome == "unseen")
    return ReplayVerdict(
        seed=seed,
        month=month,
        parse_ok=False,
        parse_error=parse_error,
        exact_close=False,
        double_entry_balanced=False,
        zero_new_regressions=False,
        ties_out_exact=False,
        initial_distance_cents=initial_distance_cents,
        residual_distance_cents=initial_distance_cents,
        other_months_changed_cents=0,
        harmed=False,
        false_positive_clean_lines=0,
        false_positive_cents=0,
        clean_month_false_alarm=False,
        expected_error_count=expected_error_count,
        resolved_error_count=0,
        fully_correct_error_count=0,
        expected_open_count=expected_open_count,
        resolved_open_count=0,
        expected_unseen_count=expected_unseen_count,
        detected_unseen_count=0,
        resolved_unseen_count=0,
        finding_resolution_rate=0.0 if expected_open_count > 0 else None,
        error_resolution_rate=0.0 if expected_error_count > 0 else None,
        accepted_cause_hits=0,
        accepted_cause_total=expected_error_count,
        accepted_cause_accuracy=0.0 if expected_error_count > 0 else None,
        unseen_error_detection_rate=0.0 if expected_unseen_count > 0 else None,
        proposed_correction_count=0,
        unbalanced_entry_count=0,
        wrong_month_entry_count=0,
        invented_id_count=0,
        invalid_cause_count=0,
        empty_correction_count=0,
        duplicate_fix_count=0,
        spurious_correction_count=0,
        ambiguous_correction_count=0,
        new_regression_count=1,
        new_regressions=(f"parse_error: {parse_error}",),
        error_results=error_results,
    )


def verdict_to_plain(verdict: ReplayVerdict) -> dict:
    return {
        "seed": verdict.seed,
        "month": verdict.month,
        "parse_ok": verdict.parse_ok,
        "parse_error": verdict.parse_error,
        "exact_close": verdict.exact_close,
        "double_entry_balanced": verdict.double_entry_balanced,
        "zero_new_regressions": verdict.zero_new_regressions,
        "ties_out_exact": verdict.ties_out_exact,
        "initial_distance_cents": verdict.initial_distance_cents,
        "residual_distance_cents": verdict.residual_distance_cents,
        "other_months_changed_cents": verdict.other_months_changed_cents,
        "harmed": verdict.harmed,
        "false_positive_clean_lines": verdict.false_positive_clean_lines,
        "false_positive_cents": verdict.false_positive_cents,
        "clean_month_false_alarm": verdict.clean_month_false_alarm,
        "expected_error_count": verdict.expected_error_count,
        "resolved_error_count": verdict.resolved_error_count,
        "fully_correct_error_count": verdict.fully_correct_error_count,
        "expected_open_count": verdict.expected_open_count,
        "resolved_open_count": verdict.resolved_open_count,
        "expected_unseen_count": verdict.expected_unseen_count,
        "detected_unseen_count": verdict.detected_unseen_count,
        "resolved_unseen_count": verdict.resolved_unseen_count,
        "finding_resolution_rate": verdict.finding_resolution_rate,
        "error_resolution_rate": verdict.error_resolution_rate,
        "accepted_cause_hits": verdict.accepted_cause_hits,
        "accepted_cause_total": verdict.accepted_cause_total,
        "accepted_cause_accuracy": verdict.accepted_cause_accuracy,
        "unseen_error_detection_rate": verdict.unseen_error_detection_rate,
        "proposed_correction_count": verdict.proposed_correction_count,
        "unbalanced_entry_count": verdict.unbalanced_entry_count,
        "wrong_month_entry_count": verdict.wrong_month_entry_count,
        "invented_id_count": verdict.invented_id_count,
        "invalid_cause_count": verdict.invalid_cause_count,
        "empty_correction_count": verdict.empty_correction_count,
        "duplicate_fix_count": verdict.duplicate_fix_count,
        "spurious_correction_count": verdict.spurious_correction_count,
        "ambiguous_correction_count": verdict.ambiguous_correction_count,
        "new_regression_count": verdict.new_regression_count,
        "new_regressions": list(verdict.new_regressions),
        "error_results": [
            {
                "error_id": item.error_id,
                "kind": item.kind,
                "variant": item.variant,
                "rules_outcome": item.rules_outcome,
                "label": item.label,
                "detected": item.detected,
                "resolved": item.resolved,
                "cause_accepted": item.cause_accepted,
                "fully_correct": item.fully_correct,
                "residual_cents": item.residual_cents,
            }
            for item in verdict.error_results
        ],
    }


def verdict_from_plain(plain: dict) -> ReplayVerdict:
    return ReplayVerdict(
        seed=plain["seed"],
        month=plain["month"],
        parse_ok=plain["parse_ok"],
        parse_error=plain["parse_error"],
        exact_close=plain["exact_close"],
        double_entry_balanced=plain["double_entry_balanced"],
        zero_new_regressions=plain["zero_new_regressions"],
        ties_out_exact=plain["ties_out_exact"],
        initial_distance_cents=plain["initial_distance_cents"],
        residual_distance_cents=plain["residual_distance_cents"],
        other_months_changed_cents=plain["other_months_changed_cents"],
        harmed=plain["harmed"],
        false_positive_clean_lines=plain["false_positive_clean_lines"],
        false_positive_cents=plain["false_positive_cents"],
        clean_month_false_alarm=plain["clean_month_false_alarm"],
        expected_error_count=plain["expected_error_count"],
        resolved_error_count=plain["resolved_error_count"],
        fully_correct_error_count=plain["fully_correct_error_count"],
        expected_open_count=plain["expected_open_count"],
        resolved_open_count=plain["resolved_open_count"],
        expected_unseen_count=plain["expected_unseen_count"],
        detected_unseen_count=plain["detected_unseen_count"],
        resolved_unseen_count=plain["resolved_unseen_count"],
        finding_resolution_rate=plain["finding_resolution_rate"],
        error_resolution_rate=plain["error_resolution_rate"],
        accepted_cause_hits=plain["accepted_cause_hits"],
        accepted_cause_total=plain["accepted_cause_total"],
        accepted_cause_accuracy=plain["accepted_cause_accuracy"],
        unseen_error_detection_rate=plain["unseen_error_detection_rate"],
        proposed_correction_count=plain["proposed_correction_count"],
        unbalanced_entry_count=plain["unbalanced_entry_count"],
        wrong_month_entry_count=plain["wrong_month_entry_count"],
        invented_id_count=plain["invented_id_count"],
        invalid_cause_count=plain["invalid_cause_count"],
        empty_correction_count=plain["empty_correction_count"],
        duplicate_fix_count=plain["duplicate_fix_count"],
        spurious_correction_count=plain["spurious_correction_count"],
        ambiguous_correction_count=plain["ambiguous_correction_count"],
        new_regression_count=plain["new_regression_count"],
        new_regressions=tuple(plain["new_regressions"]),
        error_results=tuple(ErrorAttribution(**item) for item in plain["error_results"]),
    )
