# close-checker

A synthetic nonprofit double-entry month-end close engine and [Inspect AI](https://inspect.aisi.org.uk/) evaluation harness.

`close-checker` asks a concrete operational question: in a nonprofit's month-end close, what can deterministic accounting rules settle to the cent on their own, and where rules stop, can a language model propose balanced, compliant adjusting journal entries without corrupting clean books?

## What Is Included

- **Synthetic Books Generator (`code/close_checker/generator.py`):** Generates a full fiscal year of recorded nonprofit books (~2,100 journal lines, ~400 bank feed lines, 13 seeded errors across 11 accounting failure patterns), the ground-truth clean books, and a replayable answer key. All entities, funders, donors, and vendors are synthetic.
- **Deterministic Rules Engine (`code/close_checker/close.py`, `rules.py`, `bank_matching.py`):** Runs nine deterministic nonprofit close rules (shared-cost splits, restricted fund releases, federal budget/period/unallowable-account checks, cost-reimbursement billing, and bank matching) to the cent using Python's standard library alone.
- **Zero-LLM Mechanical Baseline (`code/close_checker_eval/mechanical_baseline.py`):** Solves the remaining mechanical bank-matching items (`amount_keyed_wrong`, `entered_twice`, `bank_fee_not_recorded`) so models are credited only for accounting judgment beyond trivial heuristics.
- **Inspect AI Replay Evaluation (`code/close_checker_eval/`):** Builds zero-leakage month-end prompts (`dev`, `held_out`, and `sealed_reserve` splits) and grades model-proposed adjusting entries by replaying them through `close_year()` against the ground-truth ledger with zero LLM judge, reporting exact-close rates, false-alarm rates, regressions, and Wilson + seed-clustered bootstrap 95% confidence intervals.
- **Pre-Registration (`docs/eval-preregistration.md`):** Locks seed splits, mechanical floor metrics, pass/fail hypotheses, and spend-cap controls prior to live hosted-model evaluation.

## Quickstart

### 1. Run the zero-dependency core engine (Python 3.12+ standard library only)

```bash
cd code
python3 -B -m close_checker generate --seed 7 --out /tmp/close-checker-seed-7
python3 -B -m close_checker close /tmp/close-checker-seed-7/books.json
```

### 2. Run the full test suite (core + Hypothesis properties + Inspect AI offline harness)

```bash
cd code
uv sync --frozen
uv run python -B -m unittest discover -s tests -t .
```

### 3. Reproduce the zero-LLM mechanical baseline and offline Inspect AI smoke gate

```bash
cd code
uv run python -B -m close_checker_eval baseline --split dev --seeds 20
uv run python -B -m close_checker_eval smoke --seeds 2 --out /tmp/close-checker-smoke
uv run python -B -m close_checker_eval summary /tmp/close-checker-smoke
```

## License

MIT — see [LICENSE](LICENSE).
