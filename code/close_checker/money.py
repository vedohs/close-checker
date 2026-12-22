"""Integer-cent arithmetic: splitting an amount by weights without losing a cent, and showing cents as dollars."""

from collections.abc import Sequence


def split_by_weights(cents: int, weights: Sequence[int]) -> list[int]:
    if cents < 0:
        return [-share for share in split_by_weights(-cents, weights)]
    total_weight = sum(weights)
    if total_weight <= 0 or any(weight < 0 for weight in weights):
        raise ValueError("weights must not be negative and must sum to more than zero")
    shares = [cents * weight // total_weight for weight in weights]
    remainders = [cents * weight % total_weight for weight in weights]
    cents_left_over = cents - sum(shares)
    largest_remainder_first = sorted(range(len(weights)), key=lambda i: (-remainders[i], i))
    for i in largest_remainder_first[:cents_left_over]:
        shares[i] += 1
    return shares


def dollars(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    return f"{sign}{abs(cents) // 100:,}.{abs(cents) % 100:02d}"
