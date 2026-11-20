"""Correctness checks for the scan baseline and the heap modification.

Run from the repository root: python -m unittest discover -s tests -v
"""

from fractions import Fraction
from itertools import product
import math
import random
import unittest

import numpy as np

from src.ablation import allocate_heap_rebuild
from src.data import make_channel
from src.heap_allocator import allocate_heap
from src.metrics import energy_used, paired_speedup
from src.scan_allocator import allocate_scan
from src.scan_python import allocate_scan_python

METHODS = (allocate_scan, allocate_heap, allocate_heap_rebuild, allocate_scan_python)
CHANNEL = {"max_freq_ghz": 25.0, "f3db_ghz": [8.0, 20.0], "fibre_km": [5.0, 40.0],
           "snr0_db": [20.0, 30.0], "notch_floor_db": 30.0, "noise_ripple_db": 1.0}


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
    """Every test runs on all four allocators in METHODS."""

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

    def test_methods_agree_on_random_cases(self):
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
                for allocate in METHODS[1:]:
                    other = allocate(gains, budget, gap, cap)
                    np.testing.assert_array_equal(other.bits, scan.bits)
                    self.assertEqual(other.remaining_energy, scan.remaining_energy)
                    self.assertEqual(other.total_bits, scan.total_bits)
                    self.assertEqual(other.stop_reason, scan.stop_reason)
                heap = allocate_heap(gains, budget, gap, cap)
                # Recompute the energy from the formula, not the loop's bookkeeping.
                used = math.fsum((gap / gains * (2.0 ** heap.bits - 1)).tolist())
                tolerance = 1e-12 * max(budget, 1.0)
                self.assertLessEqual(used, budget + tolerance)
                self.assertAlmostEqual(used + heap.remaining_energy, budget,
                                       delta=tolerance)



class ChannelTests(unittest.TestCase):
    """Checks on the synthetic channel generator."""

    def test_shape_positive_and_finite(self):
        for n in (1, 64, 4096):
            g, _ = make_channel(n, [1000, n, 0], CHANNEL)
            self.assertEqual(g.shape, (n,))
            self.assertTrue(np.all(np.isfinite(g)) and np.all(g > 0))

    def test_same_seed_same_channel_different_split_different_channel(self):
        a, _ = make_channel(256, [1000, 256, 0], CHANNEL)
        b, _ = make_channel(256, [1000, 256, 0], CHANNEL)
        c, _ = make_channel(256, [2000, 256, 0], CHANNEL)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_notch_floor_and_rolloff(self):
        # Without ripple, g never drops below snr0 * rolloff * eps, and the
        # largest g is at the lowest frequency for a short fibre.
        channel = dict(CHANNEL, noise_ripple_db=0.0, fibre_km=[1.0, 1.0])
        g, params = make_channel(512, [1000, 512, 1], channel)
        f = np.arange(1, 513) / 512 * 25.0
        floor = (10 ** (params["snr0_db"] / 10) / (1 + (f / params["f3db_ghz"]) ** 2)
                 * 10 ** (-3.0))
        self.assertTrue(np.all(g >= floor * (1 - 1e-12)))
        self.assertEqual(int(np.argmax(g)), 0)

    def test_allocators_agree_on_generated_channels(self):
        for case in range(5):
            g, _ = make_channel(256, [1000, 256, case], CHANNEL)
            scan = allocate_scan(g, 256.0, 9.55, 8)
            for allocate in METHODS[1:]:
                np.testing.assert_array_equal(allocate(g, 256.0, 9.55, 8).bits, scan.bits)



class MetricsTests(unittest.TestCase):
    """Checks on the energy formula and the paired speed-up statistic."""

    def test_energy_used_matches_hand_value(self):
        # (1/1)(2**2 - 1) + (3/1)(2**1 - 1) = 3 + 3 = 6 with gap 1, g = [1, 1/3].
        self.assertEqual(energy_used([1.0, 1 / 3], np.array([2, 1]), 1.0), 6.0)

    def test_constant_ratio_gives_exact_speedup_and_ci(self):
        baseline = [2.0, 4.0, 6.0, 8.0]
        method = [1.0, 2.0, 3.0, 4.0]
        mean, low, high = paired_speedup(baseline, method, resamples=1000, seed=0)
        for value in (mean, low, high):
            self.assertAlmostEqual(value, 2.0)

    def test_ci_contains_geometric_mean(self):
        rng = np.random.default_rng(1)
        baseline = rng.uniform(1, 2, size=20)
        method = baseline / rng.uniform(3, 5, size=20)
        mean, low, high = paired_speedup(baseline, method, resamples=2000, seed=0)
        self.assertTrue(low <= mean <= high)
        self.assertTrue(3 < low and high < 5)


if __name__ == "__main__":
    unittest.main()
