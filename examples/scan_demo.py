"""Run from the repository root: python -m examples.scan_demo. (运行示例)"""

import numpy as np

from src.allocators import allocate_scan


def main():
    """Display the four outputs for the hand examples. (手算结果核对)"""
    # np.array stores the two channel qualities; initial costs are 1/g. (数组)
    gains = np.array([1.0, 1.0 / 3.0])
    cases = [
        ("Original example", 6.0, 4),
        ("Change the bit cap to 1", 6.0, 1),
        ("Change the budget to 5", 5.0, 4),
    ]
    for label, budget, cap in cases:
        # Call the scan allocator; the default gap is 1. (调用扫描函数)
        result = allocate_scan(gains, energy_budget=budget, bmax=cap)
        print(f"\n{label}: budget={budget}, cap={cap}")
        # tolist makes the NumPy vector easy to read as a Python list. (显示列表)
        print("bits =", result.bits.tolist())
        print("remaining_energy =", result.remaining_energy)
        print("total_bits =", result.total_bits)
        print("stop_reason =", result.stop_reason)


# Run the example only when this module is executed. (程序入口)
if __name__ == "__main__":
    main()
