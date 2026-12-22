"""Command line: write a generated year's books and answer key to a folder, or close a saved set of books with rules alone and print what was found."""

from __future__ import annotations

import argparse
from pathlib import Path

from close_checker.answer_key import answer_key_to_json
from close_checker.books import books_from_json, books_to_json
from close_checker.close import close_year
from close_checker.generator import generate
from close_checker.money import dollars


def main() -> None:
    parser = argparse.ArgumentParser(prog="close_checker", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generating = commands.add_parser("generate", help="write books.json and answer_key.json for one seed")
    generating.add_argument("--seed", type=int, required=True)
    generating.add_argument("--out", type=Path, required=True)
    closing = commands.add_parser("close", help="close saved books with rules alone")
    closing.add_argument("books", type=Path)
    arguments = parser.parse_args()
    if arguments.command == "generate":
        _write_generated_year(arguments.seed, arguments.out)
    else:
        _print_close(arguments.books)


def _write_generated_year(seed: int, folder: Path) -> None:
    generated = generate(seed)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "books.json").write_text(books_to_json(generated.books))
    (folder / "answer_key.json").write_text(answer_key_to_json(generated.answer_key))
    journal_lines = sum(len(entry.lines) for entry in generated.books.entries)
    print(f"seed {seed}: {len(generated.books.entries)} entries, {journal_lines} journal lines, "
          f"{len(generated.books.bank_lines)} bank lines, {len(generated.answer_key.errors)} seeded errors -> {folder}")


def _print_close(books_file: Path) -> None:
    year_close = close_year(books_from_json(books_file.read_text()))
    for month in year_close.months:
        print(f"month {month.month:02d}: {month.bank_lines_cleared} bank lines cleared, "
              f"{dollars(month.outstanding_cents)} outstanding, {len(month.settled)} settled by rule, {len(month.cannot_settle)} left open")
        for finding in month.settled:
            print(f"  settled  {finding.rule}: {finding.explanation}")
        for item in month.cannot_settle:
            print(f"  open     {getattr(item, 'rule', None) or item.kind}: {item.explanation}")


if __name__ == "__main__":
    main()
