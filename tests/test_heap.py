"""Shared contract and exact scan/heap parity checks. (对照与独立最优核对)"""

import math
import unittest
from unittest.mock import patch

import numpy as np

import test_scan as scan_contract
from src.allocators import allocate_scan
from src.heap_allocator import allocate_heap


class HeapContractTests(scan_contract.ScanTests):
    """Run the accepted 12 contract tests on the heap, including its oracle.

    Patch only the test module's allocator reference during each test; cleanup
    restores it afterwards. The scan source/tests and Fraction oracle stay
    unchanged. No production function is mocked. (复用同一套测试要求)
    """

    def setUp(self):
        """Select the heap for the inherited contract checks. (测试入口替换)"""
        replacement = patch.object(scan_contract, "allocate_scan", allocate_heap)
        replacement.start()
        self.addCleanup(replacement.stop)


class HeapParityTests(unittest.TestCase):
    """Compare every output field without dataclass array equality. (精确一致)"""

    def assert_match(self, gains, budget, gap=1.0, cap=10):
        """Check allocations, exact float bits, count and reason; return heap."""
        scan = allocate_scan(gains, budget, gap, cap)
        heap = allocate_heap(gains, budget, gap, cap)
        np.testing.assert_array_equal(heap.bits, scan.bits)
        self.assertEqual(heap.remaining_energy.hex(), scan.remaining_energy.hex())
        self.assertEqual(heap.total_bits, scan.total_bits)
        self.assertEqual(heap.stop_reason, scan.stop_reason)
        self.assertIsInstance(heap.remaining_energy, float)
        self.assertIsInstance(heap.total_bits, int)
        return heap

    def test_three_tone_hand_calculations(self):
        # Initial costs are [1, 3, 2]; only the cap changes. (今天的手算)
        cases = [(2, [2, 1, 1], 2.0, "budget_exhausted"),
                 (1, [1, 1, 1], 4.0, "all_capped")]
        for cap, bits, remaining, reason in cases:
            with self.subTest(cap=cap):
                result = self.assert_match([1.0, 1.0 / 3.0, 0.5], 10.0, cap=cap)
                np.testing.assert_array_equal(result.bits, bits)
                self.assertEqual(result.remaining_energy, remaining)
                self.assertEqual(result.total_bits, sum(bits))
                self.assertEqual(result.stop_reason, reason)

    def test_original_index_breaks_ties_after_reinsertion(self):
        # All candidates cost 2 after two purchases; insertion order differs.
        result = self.assert_match([1, 1, 0.5], 4, cap=3)
        np.testing.assert_array_equal(result.bits, [2, 1, 0])
        self.assertEqual(result.remaining_energy, 0)
        self.assertEqual(result.stop_reason, "budget_exhausted")

    def test_caps_and_infinite_eligible_costs(self):
        tiny = np.nextafter(0.0, 1.0)
        cases = [
            ([1, 0.5], 10, 1, [1, 1], 7, "all_capped"),
            ([1, tiny], 1, 1, [1, 0], 0, "budget_exhausted"),
            ([tiny, 1], 1, 1, [0, 1], 0, "budget_exhausted"),
            ([tiny], 0, 0, [0], 0, "all_capped"),
            ([1e-308], 1e308, 10, [1], 0, "budget_exhausted"),
        ]
        for gains, budget, cap, bits, remaining, reason in cases:
            with self.subTest(gains=gains, cap=cap):
                result = self.assert_match(gains, budget, cap=cap)
                np.testing.assert_array_equal(result.bits, bits)
                self.assertEqual(result.remaining_energy, remaining)
                self.assertEqual(result.stop_reason, reason)

    def test_near_ties_are_not_merged(self):
        result = self.assert_match([1.0, np.nextafter(1.0, np.inf)], 1, cap=1)
        np.testing.assert_array_equal(result.bits, [0, 1])
        self.assertGreater(result.remaining_energy, 0)

    def test_floating_development_cases_and_planned_sizes(self):
        rng = np.random.default_rng(7404)
        # These fixed correctness inputs are not final benchmark channels.
        sizes = [1, 2, 3, 16, 64] * 36 + [256, 1024] * 3
        for case, n in enumerate(sizes):
            gains = np.exp(rng.uniform(-12, 12, size=n))
            gap = float(rng.choice([1.0, 1.7, 3.0]))
            cap = int(rng.choice([0, 1, 3, 10]))
            budget = float(rng.choice([0.0, 0.5, 3.0, 30.0])) * n
            with self.subTest(case=case, n=n, cap=cap):
                self.assert_match(gains, budget, gap, cap)

    def test_parity_near_rounded_multi_tone_budgets(self):
        # A rounded formula sum is not an exact threshold. Only parity is
        # asserted here; exact optimum is checked by the separate oracle.
        for gains in [np.array([0.7, 2.3, 1.1]), np.array([1, 1.5, 3])]:
            threshold = math.fsum((1.7 / gains * (2.0**np.array([1, 2, 3]) - 1)).tolist())
            for budget in [np.nextafter(threshold, 0), threshold,
                           np.nextafter(threshold, np.inf)]:
                with self.subTest(gains=gains, budget=budget):
                    self.assert_match(gains, budget, 1.7, 4)

    def test_parity_for_repeated_discrete_gains(self):
        """Exercise many exact cost ties, not just continuous gains. (大量并列)"""
        rng = np.random.default_rng(7405)
        for case, n in enumerate([2, 3, 8, 32] * 15):
            gains = rng.choice([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0], size=n)
            gains[-1] = gains[0]  # Guarantee at least two identical gain values.
            gap = float(rng.choice([1.0, 2.0, 3.0]))
            cap = int(rng.choice([1, 2, 6]))
            budget = float(4 * n if case % 2 else 8 * n)
            with self.subTest(case=case, n=n, gap=gap, cap=cap):
                self.assert_match(gains, budget, gap, cap)

    def test_readonly_strided_input_and_independent_results(self):
        base = np.array([1.0, 99.0, 0.5, 99.0, 2.0, 99.0])
        snapshot = base.copy()
        gains = base[::2]
        gains.flags.writeable = False
        first = self.assert_match(gains, 4)
        second = allocate_heap(gains, 4)
        self.assertFalse(np.shares_memory(first.bits, second.bits))
        self.assertFalse(np.shares_memory(first.bits, gains))
        first.bits[:] = 0
        np.testing.assert_array_equal(base, snapshot)
        np.testing.assert_array_equal(second.bits, allocate_scan(gains, 4).bits)

    def test_validation_still_runs_when_cap_is_zero(self):
        for allocator in [allocate_scan, allocate_heap]:
            for gains, budget, gap in [([], 1, 1), ([0], 1, 1),
                                       ([1], -1, 1), ([1], 1, 0.5)]:
                with self.subTest(allocator=allocator.__name__, gains=gains):
                    with self.assertRaises(ValueError):
                        allocator(gains, budget, gap, 0)


if __name__ == "__main__":
    unittest.main()
