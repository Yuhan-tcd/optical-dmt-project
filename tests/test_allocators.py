"""Correctness checks for the scan baseline and the heap modification.

Run from the repository root: python -m unittest discover -s tests -v
"""

from fractions import Fraction
from itertools import product
import math
import random
import unittest

import numpy as np

from src.heap_allocator import allocate_heap
from src.scan_allocator import allocate_scan

METHODS = (allocate_scan, allocate_heap)


def exact_energy(gains, bits, gap):
    """Total energy sum_i (gap / g_i)(2**b_i - 1) in exact fractions."""
    return sum(Fraction(gap) / Fraction(gain) * (2 ** int(b) - 1)
               for gain, b in zip(gains, bits))


def exhaustive_optimum(gains, budget, gap, cap):
    """Try every allocation of a tiny case; return (max bits, min energy)."""
    best_bits, best_energy = -1, None
    for allocation in product(range(cap + 1), repeat=len(gains)):
        energy = exact_energy(gains, allocation, gap)
        count = sum(allocation)
        if energy <= budget and (count > best_bits
                                 or (count == best_bits and energy < best_energy)):
            best_bits, best_energy = count, energy
    return best_bits, best_energy


class AllocatorTests(unittest.TestCase):
    """Every test runs on both methods."""

    def test_hand_examples(self):
        # (gains, budget, gap, cap, bits, remaining, stop reason)
        cases = [
            ([1, 1 / 3], 6, 1, 4, [2, 1], 0, "budget_exhausted"),
            ([1, 1 / 3], 6, 1, 1, [1, 1], 2, "all_capped"),
            ([2], 3, 2, 5, [2], 0, "budget_exhausted"),
            # Initial costs [1, 3, 2]; only the cap changes.
            ([1, 1 / 3, 0.5], 10, 1, 2, [2, 1, 1], 2, "budget_exhausted"),
            ([1, 1 / 3, 0.5], 10, 1, 1, [1, 1, 1], 4, "all_capped"),
        ]
        for allocate in METHODS:
            for gains, budget, gap, cap, bits, remaining, reason in cases:
                with self.subTest(method=allocate.__name__, gains=gains, cap=cap):
                    result = allocate(gains, budget, gap, cap)
                    np.testing.assert_array_equal(result.bits, bits)
                    self.assertEqual(result.total_bits, sum(bits))
                    self.assertEqual(result.remaining_energy, remaining)
                    self.assertEqual(result.stop_reason, reason)

    def test_zero_budget_and_zero_cap(self):
        for allocate in METHODS:
            for budget, cap, reason in [(0, 3, "budget_exhausted"),
                                        (9, 0, "all_capped")]:
                with self.subTest(method=allocate.__name__, budget=budget, cap=cap):
                    result = allocate([1, 0.5], budget, bmax=cap)
                    np.testing.assert_array_equal(result.bits, [0, 0])
                    self.assertEqual(result.remaining_energy, budget)
                    self.assertEqual(result.stop_reason, reason)

    def test_ties_go_to_lower_index(self):
        # Costs [1, 2, 2]: after the first purchase all three cost 2.
        for allocate in METHODS:
            with self.subTest(method=allocate.__name__):
                np.testing.assert_array_equal(
                    allocate([1, 0.5, 0.5], 3, bmax=3).bits, [2, 0, 0])
                np.testing.assert_array_equal(
                    allocate([1, 0.5, 0.5], 3, bmax=1).bits, [1, 1, 0])

    def test_budget_boundary(self):
        # Two bits on g=1 cost exactly 1 + 2 = 3.
        for allocate in METHODS:
            with self.subTest(method=allocate.__name__):
                self.assertEqual(allocate([1], np.nextafter(3.0, 0)).total_bits, 1)
                self.assertEqual(allocate([1], 3.0).total_bits, 2)

    def test_input_unchanged_and_output_shape(self):
        gains = np.array([1.0, 0.5, 2.0])
        snapshot = gains.copy()
        for allocate in METHODS:
            with self.subTest(method=allocate.__name__):
                result = allocate(gains, 4)
                np.testing.assert_array_equal(gains, snapshot)
                self.assertEqual(result.bits.shape, gains.shape)
                self.assertTrue(np.isfinite(result.remaining_energy))

    def test_invalid_inputs(self):
        cases = [([], 1, 1, 4), ([0, 1], 1, 1, 4), ([1, np.nan], 1, 1, 4),
                 ([1], -1, 1, 4), ([1], 1, 0.5, 4), ([1], 1, np.inf, 4),
                 ([1], 1, 1, -1),
                 ([1], 1, 1, 2.5)]
        for allocate in METHODS:
            for gains, budget, gap, cap in cases:
                with self.subTest(method=allocate.__name__, gains=gains,
                                  budget=budget, gap=gap, cap=cap):
                    with self.assertRaises(ValueError):
                        allocate(gains, budget, gap, cap)

    def test_matches_exhaustive_optimum(self):
        """Greedy must reach the maximum bit count at the minimum energy.

        Gains and gaps are chosen so every cost is exact in float64.
        """
        rng = random.Random(7303)
        for case in range(300):
            n, cap = rng.randint(1, 4), rng.randint(0, 3)
            gains = [rng.choice([0.5, 1.0, 2.0, 4.0]) for _ in range(n)]
            gap = rng.choice([1, 2])
            full = exact_energy(gains, [cap] * n, gap)
            budget = full * Fraction(rng.randint(0, 20), 16)
            best_bits, best_energy = exhaustive_optimum(gains, budget, gap, cap)
            for allocate in METHODS:
                with self.subTest(method=allocate.__name__, case=case):
                    result = allocate(gains, float(budget), gap, cap)
                    self.assertEqual(result.total_bits, best_bits)
                    self.assertEqual(exact_energy(gains, result.bits, gap), best_energy)

    def test_scan_and_heap_agree_on_random_cases(self):
        """Same bits, energy, count and stop reason on continuous and tied gains."""
        rng = np.random.default_rng(7404)
        for case in range(200):
            n = int(rng.choice([1, 3, 16, 64, 256]))
            if case % 2:
                gains = np.exp(rng.uniform(-6, 6, size=n))
            else:  # Few distinct values, so many exact cost ties.
                gains = rng.choice([0.5, 1.0, 2.0, 3.0], size=n)
            gap = float(rng.choice([1.0, 1.7, 3.0]))
            cap = int(rng.choice([0, 1, 3, 10]))
            budget = float(rng.choice([0.5, 3.0, 30.0])) * n
            with self.subTest(case=case, n=n, cap=cap):
                scan = allocate_scan(gains, budget, gap, cap)
                heap = allocate_heap(gains, budget, gap, cap)
                np.testing.assert_array_equal(heap.bits, scan.bits)
                self.assertEqual(heap.remaining_energy, scan.remaining_energy)
                self.assertEqual(heap.total_bits, scan.total_bits)
                self.assertEqual(heap.stop_reason, scan.stop_reason)
                # Recompute the energy from the formula, not the loop's bookkeeping.
                used = math.fsum((gap / gains * (2.0 ** heap.bits - 1)).tolist())
                tolerance = 1e-12 * max(budget, 1.0)
                self.assertLessEqual(used, budget + tolerance)
                self.assertAlmostEqual(used + heap.remaining_energy, budget,
                                       delta=tolerance)


if __name__ == "__main__":
    unittest.main()
