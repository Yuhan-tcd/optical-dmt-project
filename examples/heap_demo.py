"""Compare both allocators: python -m examples.heap_demo. (手算与对照)"""

import numpy as np

from src.allocators import allocate_scan
from src.common import same_result
from src.heap_allocator import allocate_heap


def main():
    """Show both results for two hand-solved cases. (只改变比特上限)"""
    # With gap=1, initial prices are 1/g = [1, 3, 2]. (信道参数转价格)
    gains = np.array([1.0, 1.0 / 3.0, 0.5])
    for cap in (2, 1):
        scan = allocate_scan(gains, energy_budget=10.0, bmax=cap)
        heap = allocate_heap(gains, energy_budget=10.0, bmax=cap)

        # Compare bits, exact remaining energy, total and stop reason.
        # same_result returns True only if all four fields agree. (四项核对)
        assert same_result(scan, heap), "Scan and heap results differ."
        print(f"\nBudget = 10.0, bit cap = {cap}")
        for name, result in (("Scan", scan), ("Heap", heap)):
            # tolist displays the NumPy allocation as a plain list. (显示分配)
            print(f"{name}: bits={result.bits.tolist()}, "
                  f"remaining={result.remaining_energy}, "
                  f"total_bits={result.total_bits}, "
                  f"stop_reason={result.stop_reason}")
        print("All four fields match.")


if __name__ == "__main__":
    main()
