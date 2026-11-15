"""Scan baseline on a two-tone hand example: python -m examples.scan_demo"""

import numpy as np

from src.scan_allocator import allocate_scan


def main():
    # With gap = 1 the first-bit costs are 1 / g = [1, 3].
    gains = np.array([1.0, 1.0 / 3.0])
    cases = [
        ("Original example", 6.0, 4),
        ("Bit cap changed to 1", 6.0, 1),
        ("Budget changed to 5", 5.0, 4),
    ]
    for label, budget, cap in cases:
        result = allocate_scan(gains, energy_budget=budget, bmax=cap)
        print(f"\n{label}: budget={budget}, cap={cap}")
        print("bits =", result.bits.tolist())
        print("remaining_energy =", result.remaining_energy)
        print("total_bits =", result.total_bits)
        print("stop_reason =", result.stop_reason)


if __name__ == "__main__":
    main()
