"""Tests the cent-exact split of an amount by weights, against worked examples and as a property over generated cases."""

import unittest

from hypothesis import given
from hypothesis import strategies as st

from close_checker.money import dollars, split_by_weights


class SplitByWeights(unittest.TestCase):
    def test_even_split_gives_the_odd_cent_to_the_first_share(self):
        self.assertEqual(split_by_weights(100, [1, 1, 1]), [34, 33, 33])

    def test_exact_percentages_split_exactly(self):
        self.assertEqual(split_by_weights(1000, [40, 30, 20, 10]), [400, 300, 200, 100])

    def test_leftover_cent_goes_to_the_largest_remainder(self):
        self.assertEqual(split_by_weights(10001, [35, 40, 15, 10]), [3500, 4001, 1500, 1000])

    def test_a_credit_splits_like_its_debit(self):
        self.assertEqual(split_by_weights(-100, [1, 1, 1]), [-34, -33, -33])

    @given(
        cents=st.integers(min_value=-5_000_000, max_value=5_000_000),
        weights=st.lists(st.integers(min_value=0, max_value=60), min_size=1, max_size=6).filter(lambda weights: sum(weights) > 0),
    )
    def test_no_cent_is_lost_and_no_share_strays_a_cent_from_proportion(self, cents, weights):
        shares = split_by_weights(cents, weights)
        self.assertEqual(sum(shares), cents)
        for share, weight in zip(shares, weights):
            self.assertLess(abs(share * sum(weights) - cents * weight), sum(weights))

    def test_weights_that_sum_to_nothing_are_refused(self):
        with self.assertRaises(ValueError):
            split_by_weights(100, [0, 0])

    def test_negative_weights_and_empty_weights_are_refused(self):
        with self.assertRaises(ValueError):
            split_by_weights(100, [10, -5])
        with self.assertRaises(ValueError):
            split_by_weights(100, [])


class Dollars(unittest.TestCase):
    def test_cents_read_as_dollars(self):
        self.assertEqual(dollars(0), "0.00")
        self.assertEqual(dollars(123456), "1,234.56")
        self.assertEqual(dollars(-5), "-0.05")


if __name__ == "__main__":
    unittest.main()
