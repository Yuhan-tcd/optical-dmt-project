"""Implementation control: the baseline scan written in plain Python.

Same algorithm and floating-point operations as allocate_scan, but the
search for the cheapest tone is a Python loop over a list instead of NumPy
calls. Comparing it with allocate_heap (also plain Python) separates the gain
of O(log N) selection from the different constant costs of NumPy and Python.
"""

import numpy as np

from src.common import AllocationResult, initialize


def allocate_scan_python(g, energy_budget, gap=1.0, bmax=10):
    """Same inputs, outputs and tie rule as allocate_scan.

    Time O(N(B+1)) for B purchased bits; extra space O(N).
    """
    bits_array, costs_array, remaining, cap = initialize(g, energy_budget, gap, bmax)
    bits = bits_array.tolist()
    costs = costs_array.tolist()
    total_bits = 0

    while True:
        # 1-2. One pass over all tones: the first tone below the cap with the
        # smallest cost, so exact ties go to the lower index, as with argmin.
        i = -1
        for j, cost in enumerate(costs):
            if bits[j] < cap and (i < 0 or cost < next_cost):
                i, next_cost = j, cost
        if i < 0:
            stop_reason = "all_capped"
            break
        if next_cost > remaining:
            stop_reason = "budget_exhausted"
            break

        # 3. Pay the current cost, then double this tone's next-bit cost.
        remaining -= next_cost
        bits[i] += 1
        total_bits += 1
        costs[i] = next_cost * 2.0

    return AllocationResult(np.array(bits, dtype=np.int64), remaining, total_bits,
                            stop_reason)
