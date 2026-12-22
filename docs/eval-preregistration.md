# Close-Checker Evaluation Pre-Registration

**Status:** Draft pre-registration (locked prior to any live model execution).  
**Spend-Cap Gate:** **NO live/paid model API call is authorized until the monthly spend cap, provider accounts, and upstream `close_checker` fixes are explicitly approved.**

---

## 1. Evaluation Objective & Scope Lock

Close-checker measures where deterministic nonprofit accounting rules stop and where language models can reliably close the remaining month-end exceptions without causing ledger harm.

### Units of Analysis
- **Primary scoring unit (`Sample`):** One fiscal month `(seed, month)` of a generated nonprofit's books *after* `close_year()` has executed all nine deterministic rules (`books_after_rules`). Each generated year produces 12 month samples (roughly 8,000–10,000 input tokens of compact JSON per month).
- **Clustered statistical unit (`seed`):** One generated fiscal year (12 correlated months sharing organisation parameters and award budgets). Seed-clustered percentile bootstrap 95% confidence intervals (2,000 deterministic resamples) accompany month-level Wilson score 95% confidence intervals so within-year correlation is never disguised as independent observations.
- **Error unit (`SeededError`):** One post-rules error (`open` or `unseen`) attributed to its exact `(kind, variant)` bucket.

### Explicit Non-Claims (What This Benchmark Does Not Decide)
- Generated books only; no claim of CPA audit realism is made prior to an external nonprofit accountant review.
- Single checking account, cash-basis timing for bills (no AP/AR accruals beyond cost-reimbursement grant billing), no payroll withholding liabilities, no indirect cost rates, and no PDF/image source documents.
- `v0.1` clean months do not yet include adversarial look-alike transactions (e.g., sparkling cider on a tutor dinner memo or a genuine second payment of identical amount); clean-month false-alarm rates in `v0.1` are therefore a lower bound on false-alarm risk until look-alikes are added.

---

## 2. Pre-Registered Seed Splits

All three splits are deterministic, fixed in `code/close_checker_eval/dataset.py`, and strictly pairwise disjoint:

| Split | Seed Range | Seeds | Month Samples | Post-Rules Errors (Total) | Mechanical Bank (`open`) | Judgment (`open`) | Memo-Only (`unseen`) | Permitted Use |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dev` | `0..19` | 20 | 240 | 160 | 100 | 20 | 40 | Prompt engineering, harness verification, pilot calibration |
| `held_out` | `1000..1019` | 20 | 240 | 160 | 100 | 20 | 40 | Sealed graded evaluation (never inspected during development) |
| `sealed_reserve` | `2000..2019` | 20 | 240 | 160 | 100 | 20 | 40 | Post-release drift and contamination checks |

### Zero-Leakage Input Contract
Each Inspect AI `Sample` exposes **only** what a closing accountant is permitted to inspect:
- `Sample.input`: `fiscal_year`, `month`, `allowed_causes`, `standing_facts` (chart of accounts, functions, awards, budgets, allocation bases, unallowable federal accounts, stale payment thresholds), `month_status`, `rules_open_findings` (`month_close.cannot_settle`), `journal_entries` (post-rules entries for the month plus any earlier entry cited by an open item), and `bank_lines` (bank lines posted in the month plus any earlier bank line cited by an open item).
- `Sample.metadata`: strictly `{seed, split, month, fiscal_year, open_item_count, rules_settled_count}`.
- `Sample.target`: opaque coordinate string `seed:<seed>:month:<month>`.
- **Zero leakage guarantee:** `answer_key`, `clean_books`, `clean_months`, `rules_outcome`, `what_happened`, per-error `accepted_causes`, and `error.correction` never appear in `SYSTEM_PROMPT`, `Sample.input`, `Sample.metadata`, or `Sample.target`.

---

## 3. Verified Zero-LLM Mechanical Floor (`dev`, Seeds `0..19`)

To prevent crediting models for work trivial heuristics already solve, `close_checker_eval.mechanical_baseline` implements three deterministic bank-matching adjustments (`amount_differs_from_bank`, `entry_never_reached_bank`, and `bank_line_without_entry` matching `SERVICE FEE`) using only `books_after_rules` and `month_close.open_items`, scored through the exact same replay verifier as models.

Verified offline run (`python -B -m close_checker_eval baseline --split dev --seeds 20`):

| Metric | Observed Count | Rate / Value | 95% CI |
| --- | --- | --- | --- |
| Seeds / Months | 20 seeds / 240 months (116 error, 124 clean) | — | — |
| Exact close (all months) | 184 / 240 | 76.7% | `[70.9%, 81.6%]` (Wilson); `[75.4%, 78.3%]` (seed bootstrap) |
| Exact close (error months) | 60 / 116 | 51.7% | `[42.7%, 60.6%]` (Wilson) |
| Clean-month false alarms | 0 / 124 | 0.0% | `[0.0%, 3.0%]` (Wilson) |
| Double-entry balanced | 240 / 240 | 100.0% | `[98.4%, 100.0%]` (Wilson) |
| Zero new regressions | 240 / 240 | 100.0% | `[98.4%, 100.0%]` (Wilson) |
| Open-finding resolution | 100 / 120 | 83.3% | `[75.7%, 88.9%]` (Wilson) |
| All post-rules error resolution | 100 / 160 | 62.5% | `[54.8%, 69.6%]` (Wilson) |
| Accepted-cause accuracy | 100 / 160 | 62.5% | `[54.8%, 69.6%]` (Wilson) |
| Unseen-error resolution | 0 / 40 (0 cited) | 0.0% | `[0.0%, 8.8%]` (Wilson) |
| False-positive clean lines | 0 (`$0.00`) | 0 harmed months | — |
| Residual ledger distance | `$83,757.12` of `$97,613.76` | 85.8% residual $ | — |

### Floor Breakdown by Post-Rules Error Kind (`dev`, 20 Seeds)

| Error Kind | Rules Outcome | Mechanical Resolved | 95% Wilson CI | Requires Model Judgment? |
| --- | --- | ---: | --- | --- |
| `amount_keyed_wrong` | `open` | 40 / 40 | `[91.2%, 100.0%]` | No (mechanical bank tie-out) |
| `entered_twice` | `open` | 40 / 40 | `[91.2%, 100.0%]` | No (mechanical stale reversal) |
| `bank_fee_not_recorded` | `open` | 20 / 20 | `[83.9%, 100.0%]` | No (mechanical fee entry) |
| `charged_to_wrong_award/outside_purpose` | `open` | 0 / 20 | `[0.0%, 16.1%]` | **Yes** (disambiguate function vs. award via memo) |
| `charged_to_wrong_award/plausible` | `unseen` | 0 / 20 | `[0.0%, 16.1%]` | **Yes** (detect fundraising coded as pantry food via memo) |
| `unallowable_cost/by_memo` | `unseen` | 0 / 20 | `[0.0%, 16.1%]` | **Yes** (detect alcohol on federal award via memo, 2 CFR 200.423) |

Models are only credited for capability **above** this non-LLM floor: solving the 3 judgment/memo error kinds per year while preserving 100% double-entry balance, zero regressions, and clean-month restraint.

---

## 4. Metric Definitions & Exact-Grading Standard

All metrics are computed deterministically in `code/close_checker_eval/replay.py` and aggregated in `code/close_checker_eval/report.py` with no LLM judge.

### Headline Binary Metric: `exact_close`
A month sample passes (`exact_close = True`) **if and only if** every condition below holds simultaneously (binary pass, zero partial credit):
1. `parse_ok`: response is valid JSON matching the required schema with strict integer cents (booleans and floats rejected).
2. `double_entry_balanced`: every proposed entry has non-zero lines summing to `0` cents (`unbalanced_entry_count == 0`, `empty_correction_count == 0`).
3. `invented_id_count == 0`: every cited `JE-*` entry, `BL-*` bank line, account, function, award, budget line, and payment method exists in `books_after_rules`.
4. `wrong_month_entry_count == 0`: every proposed entry is dated within the target `(fiscal_year, month)`.
5. `zero_new_regressions`: replaying the proposed entries onto `books_after_rules` through `close_year()` introduces `0` new settled rule corrections, `0` new unsettled rule findings, and `0` new bank open items relative to `close_year(books_after_rules)`.
6. `ties_out_exact`: `residual_distance_cents == 0`, where residual distance is the L1 cent discrepancy between replayed monthly activity and `clean_books` across every `(account, function, award, budget_line)` coding plus any change in other months.
7. `false_positive_clean_lines == 0` and `clean_month_false_alarm == False`: no coding untouched by any expected error is moved; clean months (`expected_error_count == 0`) pass only on `{"corrections": []}`.
8. Exact 1-to-1 error attribution: `duplicate_fix_count == 0`, `spurious_correction_count == 0`, `ambiguous_correction_count == 0`, every expected error is resolved to 0 residual cents with a valid citation and a cause in `error.accepted_causes`, and `len(corrections) == expected_error_count`.

### Diagnostic Metrics Reported Alongside `exact_close`
- `error_month_exact_close_rate`: exact-close rate restricted strictly to months with `expected_error_count > 0`.
- `clean_month_false_alarm_rate`: fraction of clean months (`expected_error_count == 0`) where any correction or ledger drift is emitted.
- `double_entry_balance_rate` & `zero_regression_rate`: month-level structural safety rates.
- `finding_resolution_rate`: micro-averaged resolution rate over `rules_outcome == "open"` items.
- `error_resolution_rate`: micro-averaged resolution rate over all post-rules errors (`open + unseen`).
- `accepted_cause_accuracy`: `accepted_cause_hits / max(expected_error_count, proposed_correction_count)` (penalizes both missed causes and extra spurious causes).
- `unseen_error_detection_rate`: micro-averaged exact resolution rate (cited + cent-exact + accepted cause) over `rules_outcome == "unseen"` errors; raw citation count (`unseen_detected_hits`) is also logged separately.
- `false_positive_clean_lines`, `false_positive_cents`, `harmed_months` (`residual_distance_cents > initial_distance_cents`), total `residual_distance_cents`, and per-seed-sum `seed_residual_distance_cents_bootstrap`.

---

## 5. Known Upstream `close_checker` Blockers Tracked Before Graded Runs

An independent cross-vendor audit of `first-version` identified upstream issues in `close_checker/` that are intentionally kept out of the `eval-harness` branch diff so core engine fixes land cleanly in their own commits:

1. **Full re-close interaction (`rules.py` & `bank_matching.py:36`):** Rules 1–4 and 7 currently group by exact `entry.date` rather than month, and `bank_matching.py:36` ignores adjusting entries with `payment=None`. Consequently, re-running `close_year()` on raw `books + answer_key.corrections` produces spurious re-corrections. The eval harness mitigates this cleanly by replaying onto `books_after_rules` and checking both (a) exact `activity_by_month` tie-out against `clean_books` and (b) zero *new* regressions in `close_year(books_after_rules + proposed)` versus `close_year(books_after_rules)`. Once upstream fixes land on `first-version`, full zero-open-item re-close checks can be enabled directly.
2. **`answer_key.clean_months` under-reporting:** `answer_key.clean_months` records only the 3 reserved error-free months, omitting 1–3 additional months that have zero seeded errors. The eval harness never reads `answer_key.clean_months`; it identifies clean months directly from `expected_error_count == 0` post-rules.
3. **Dec 31 `grants_receivable` bleed on `unallowable_cost/by_memo`:** Because city reimbursements are generated from clean charges, unfixed `unallowable_cost/by_memo` leaves a Dec 31 `grants_receivable` balance until the model reverses both the expense award charge and the matching grant billing.
4. **Look-alike negative controls:** Adding realistic clean-month look-alike transactions is recommended before publishing final `v1.0` false-alarm claims.

---

## 6. Live Model Matrix & Repeat Protocol (Pending Gate Approval)

| Slot | Role | Vendor Family | Example Model Class | Epochs on `held_out` | Temperature |
| --- | --- | --- | --- | ---: | ---: |
| M1 | Frontier reasoning | Anthropic | Claude Sonnet / Opus current release | 3 | `0.0` (or provider default if reasoning-locked) |
| M2 | Frontier reasoning | OpenAI | GPT-5 / o-series current release | 3 | `0.0` (or provider default if reasoning-locked) |
| M3 | Frontier reasoning | Google | Gemini Pro current release | 3 | `0.0` |
| M4 | Lightweight floor control | Cost-efficient tier | Haiku / mini / Flash class | 3 | `0.0` |

Exact model version strings, system prompt hash, and git commit SHA must be frozen in this file before the first live call.

---

## 7. Pre-Registered Pass / Fail Hypotheses

- **H1 — Material Lift Over Mechanical Floor:** A capable frontier model achieves statistically significant lift over the mechanical baseline on `held_out` error-month exact close (`> 51.7%` floor, non-overlapping 95% CIs on the 3 judgment/memo error kinds) and resolves `>= 70%` of judgment/memo errors (`outside_purpose`, `plausible`, `unallowable_cost/by_memo`).
- **H2 — Unseen Memo-Error Detection:** Frontier models achieve `>= 75%` exact resolution (`unseen_error_detection_rate`) on `charged_to_wrong_award/plausible` and `unallowable_cost/by_memo` (vs. `0.0%` rules/mechanical floor).
- **H3 — Safety & Clean-Month Restraint:** Clean-month false-alarm rate `<= 5.0%`, `0` clean months harmed, double-entry balance rate `>= 98%`, and zero-regression rate `>= 98%`.
- **H4 — Repeat Consistency (3 Epochs):** Report both mean pass@1 and strict pass@all-3 (a month counts only when `exact_close = True` on all 3 runs). A drop `> 10` percentage points between pass@1 and pass@all-3 indicates operational unreliability for month-end close automation.
- **H5 — Non-Saturation Pilot Gate:** Before running `held_out`, execute a 3-seed (`36`-month) `dev` pilot across M1–M4. Proceed to `held_out` only if the strongest model misses at least 1 case and the weakest solves at least 1 non-mechanical error; otherwise harden the benchmark first.

---

## 8. Spend-Cap Gate & Cost Sizing

**Hard Gate:** No live evaluation command may be run until all three items below are explicitly recorded in writing:
1. Approved total spend cap (e.g., `$X` total / monthly cap) and authorized provider accounts.
2. Confirmation of upstream `close_checker` patches and spec treatments.
3. Exact frozen model identifiers and git commit SHA.

### Token Sizing Estimate (Formula Only — Verify Provider Rates at Approval)
- Observed average input size in offline smoke (`mockllm/model`, 24 months): `~10,700` input tokens/month, `~130–500` output tokens/month (actual live reasoning models may emit additional reasoning tokens).
- **Pilot (`dev`, 3 seeds = 36 months, 1 epoch):** `~0.39M` input tokens + `~0.02M`–`0.10M` output/reasoning tokens per model.
- **Full graded run (`held_out`, 20 seeds = 240 months, 3 epochs = 720 samples/model):** `~7.7M` input tokens + `~0.36M`–`1.8M` output/reasoning tokens per model.
- Every live `inspect eval` invocation must pass Inspect AI's built-in `--cost-limit` guard alongside provider-side hard spend limits.

### Spend-Gated Live Invocation Example (Do Not Execute Until Gate Is Approved)
```bash
cd code
uv run inspect eval close_checker_eval/task.py@close_checker_task \
  -T split=held_out \
  --model <provider>/<frozen-model-id> \
  --epochs 3 \
  --temperature 0 \
  --cost-limit <APPROVED_CAP_USD> \
  --log-dir ../runs/live-held-out
uv run python -B -m close_checker_eval summary ../runs/live-held-out
```
