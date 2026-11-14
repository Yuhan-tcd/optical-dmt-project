"""Independent hand, boundary and exhaustive checks; not timing experiments."""

from fractions import Fraction
from itertools import product
import math
import random
import unittest

import numpy as np

from src.allocators import AllocationResult, allocate_scan


def exact_energy(gains, bits, gap=1):
    """Evaluate the model with exact rational arithmetic. (独立能量公式)

    This test-only oracle uses the formula, not the greedy implementation or
    its cost updates. Dyadic gains/gaps/budgets in exhaustive cases keep the
    implementation's comparisons exactly representable in float64 too.
    """
    return sum(
        (Fraction(gap) / Fraction(float(gain))) * (2 ** int(count) - 1)
        for gain, count in zip(gains, bits)
    )


def exhaustive_optimum(gains, budget, gap, cap):
    """Enumerate EVERY capped allocation for tiny cases. (穷举最优解)

    Return maximum feasible bit count and its minimum energy. We deliberately
    do not require one particular vector when the optimum is nonunique.
    Exponential enumeration is a correctness oracle, never a timed baseline.
    """
    best_bits = -1
    best_energy = None
    for allocation in product(range(cap + 1), repeat=len(gains)):
        energy = exact_energy(gains, allocation, gap)
        count = sum(allocation)
        if energy <= Fraction(budget):
            if count > best_bits or (count == best_bits and energy < best_energy):
                best_bits, best_energy = count, energy
    return best_bits, best_energy


class ScanTests(unittest.TestCase):
    """Verify the course model and function contract. (正确性检查)"""

    def test_hand_examples_and_gap(self):
        cases = [
            ([1, 1 / 3], 6, 1, 4, [2, 1], 0, "budget_exhausted"),
            ([1, 1 / 3], 6, 1, 1, [1, 1], 2, "all_capped"),
            ([1, 1], 3, 1, 4, [1, 1], 1, "budget_exhausted"),
            ([1, 1], 4, 1, 4, [2, 1], 0, "budget_exhausted"),
            ([2], 3, 2, 5, [2], 0, "budget_exhausted"),
            # Next costs [3, 2] share a log2 bucket but are NOT a tie.
            ([1, 1.5], 2, 3, 4, [0, 1], 0, "budget_exhausted"),
        ]
        for gains, budget, gap, cap, bits, remaining, reason in cases:
            with self.subTest(gains=gains, budget=budget, gap=gap, cap=cap):
                result = allocate_scan(gains, budget, gap, cap)
                self.assertIsInstance(result, AllocationResult)
                np.testing.assert_array_equal(result.bits, bits)
                self.assertEqual(result.total_bits, sum(bits))
                self.assertEqual(result.remaining_energy, remaining)
                self.assertEqual(result.stop_reason, reason)

    def test_zero_budget_zero_cap_and_unaffordable(self):
        for budget, cap, reason in [(0, 3, "budget_exhausted"),
                                   (9, 0, "all_capped"),
                                   (0.5, 3, "budget_exhausted")]:
            with self.subTest(budget=budget, cap=cap):
                result = allocate_scan([1, 0.5], budget, bmax=cap)
                np.testing.assert_array_equal(result.bits, [0, 0])
                self.assertEqual(result.remaining_energy, budget)
                self.assertEqual(result.stop_reason, reason)

    def test_ties_and_skipping_capped_tones(self):
        # Costs [1, 2, 2]: after the first purchase all three tie at 2.
        result = allocate_scan([1, 0.5, 0.5], 3, bmax=3)
        np.testing.assert_array_equal(result.bits, [2, 0, 0])
        result = allocate_scan([1, 0.5, 0.5], 3, bmax=1)
        np.testing.assert_array_equal(result.bits, [1, 1, 0])

    def test_nextafter_budget_boundaries_without_extra_tolerance(self):
        for threshold, below_bits, at_bits in [(1.0, [0], [1]),
                                               (3.0, [1], [2])]:
            below = allocate_scan([1], np.nextafter(threshold, 0), bmax=4)
            at = allocate_scan([1], threshold, bmax=4)
            above = allocate_scan([1], np.nextafter(threshold, np.inf), bmax=4)
            np.testing.assert_array_equal(below.bits, below_bits)
            np.testing.assert_array_equal(at.bits, at_bits)
            np.testing.assert_array_equal(above.bits, at_bits)

    def test_does_not_mutate_or_alias_inputs(self):
        original = np.array([1.0, 0.5, 2.0])
        snapshot = original.copy()
        original.flags.writeable = False
        result = allocate_scan(original, 4)
        np.testing.assert_array_equal(original, snapshot)
        self.assertFalse(np.shares_memory(result.bits, original))
        self.assertEqual(result.bits.shape, original.shape)
        self.assertTrue(np.issubdtype(result.bits.dtype, np.integer))
        self.assertIsInstance(result.remaining_energy, float)

    def test_invalid_gains(self):
        invalid = [[], 1.0, [[1, 2]], [0, 1], [-1, 1], [np.nan],
                   [np.inf], [True, False], ["1", "2"], [1 + 0j], [None],
                   np.ma.array([1.0, 2.0], mask=[True, False])]
        for gains in invalid:
            with self.subTest(gains=gains), self.assertRaises(ValueError):
                allocate_scan(gains, 2)

    def test_invalid_budget_gap_and_cap(self):
        for budget in [-1, np.nan, np.inf, True, "2", 1 + 0j, [2]]:
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                allocate_scan([1], budget)
        for gap in [0.5, -1, np.nan, np.inf, True, "1", 1 + 0j, [1]]:
            with self.subTest(gap=gap), self.assertRaises(ValueError):
                allocate_scan([1], 2, gap=gap)
        for cap in [-1, 1.0, np.nan, np.inf, True, np.bool_(False), "2", 2**63]:
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                allocate_scan([1], 2, bmax=cap)

    def test_numpy_scalars_are_supported(self):
        result = allocate_scan([1], np.float64(3), np.float64(1), np.int64(2))
        np.testing.assert_array_equal(result.bits, [2])
        self.assertEqual(result.stop_reason, "all_capped")

    def test_unrepresentably_large_cost_is_unaffordable(self):
        # Finite positive gains can still produce an infinite float64 ratio.
        tiny = np.nextafter(0.0, 1.0)
        result = allocate_scan([tiny], 1.0)
        np.testing.assert_array_equal(result.bits, [0])
        self.assertEqual(result.remaining_energy, 1.0)
        # After one affordable purchase, doubling may overflow too.
        result = allocate_scan([1e-308], 1e308)
        np.testing.assert_array_equal(result.bits, [1])
        self.assertTrue(math.isfinite(result.remaining_energy))

    def test_strict_numpy_error_mode_with_a_large_finite_gain(self):
        # Local handling keeps caller error settings unchanged. (局部浮点设置)
        with np.errstate(all="raise"):
            result = allocate_scan([np.finfo(float).max], 0, bmax=1)
            np.testing.assert_array_equal(result.bits, [0])
            self.assertEqual(result.remaining_energy, 0.0)
            self.assertEqual(np.geterr()["under"], "raise")

    def test_exact_exhaustive_optima_on_300_tiny_cases(self):
        rng = random.Random(7303)  # Fixed development checks, not test channels.
        for case in range(300):
            n = rng.randint(1, 4)
            cap = rng.randint(0, 3)
            if case < 80:
                # Preserve the original dyadic cases. (保留原先 80 例)
                gains = [rng.choice([0.5, 1.0, 2.0, 4.0]) for _ in range(n)]
                gap = rng.choice([1, 2])
            else:
                # Base costs [4, 3, 2, 1] also test non-power-of-two ratios.
                gains = [rng.choice([0.75, 1.0, 1.5, 3.0]) for _ in range(n)]
                gap = 3
            full_energy = exact_energy(gains, [cap] * n, gap)
            budget = full_energy * Fraction(rng.randint(0, 20), 16)
            result = allocate_scan(gains, float(budget), gap, cap)
            optimum, minimum_energy = exhaustive_optimum(gains, budget, gap, cap)
            with self.subTest(case=case, n=n, cap=cap, budget=budget):
                self.assertEqual(result.total_bits, optimum)
                self.assertEqual(exact_energy(gains, result.bits, gap), minimum_energy)
                self.assertLessEqual(minimum_energy, budget)
                self.assertEqual(Fraction(result.remaining_energy), budget - minimum_energy)

    def test_floating_point_invariants_on_development_inputs(self):
        rng = np.random.default_rng(7304)
        for n in [1, 3, 16, 64, 1024]:
            gains = np.exp(rng.uniform(-5, 5, size=n))
            budget, gap, cap = 3.0 * n, 1.7, 10
            result = allocate_scan(gains, budget, gap, cap)
            # Recompute from the mathematical formula, not loop bookkeeping.
            energy = math.fsum((gap / gains * (2.0**result.bits - 1.0)).tolist())
            tolerance = 1e-12 + 1e-12 * abs(budget)
            with self.subTest(n=n):
                self.assertTrue(np.all((result.bits >= 0) & (result.bits <= cap)))
                self.assertEqual(result.total_bits, sum(map(int, result.bits)))
                self.assertTrue(math.isfinite(result.remaining_energy))
                self.assertGreaterEqual(result.remaining_energy, 0)
                self.assertLessEqual(energy, budget + tolerance)
                self.assertAlmostEqual(energy + result.remaining_energy,
                                       budget, delta=tolerance)


if __name__ == "__main__":
    unittest.main()
