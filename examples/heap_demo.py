"""Scan and heap side by side on a three-tone hand example.

Run from the repository root: python -m examples.heap_demo
"""

import numpy as np

from src.heap_allocator import allocate_heap
from src.scan_allocator import allocate_scan


def main():
    # With gap = 1 the first-bit costs are 1 / g = [1, 3, 2].
    gains = np.array([1.0, 1.0 / 3.0, 0.5])
    for cap in (2, 1):
        print(f"\nBudget = 10.0, bit cap = {cap}")
        for name, allocate in (("Scan", allocate_scan), ("Heap", allocate_heap)):
            result = allocate(gains, energy_budget=10.0, bmax=cap)
            print(f"{name}: bits={result.bits.tolist()}, "
                  f"remaining={result.remaining_energy}, "
                  f"total_bits={result.total_bits}, "
                  f"stop_reason={result.stop_reason}")


if __name__ == "__main__":
    main()
