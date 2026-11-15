"""Baseline: greedy bit loading that scans all tones for the cheapest bit.

This is the discrete marginal-energy core of Campello (1999), without the
paper's accelerations.
"""

import numpy as np

from src.common import AllocationResult, initialize


def allocate_scan(g, energy_budget, gap=1.0, bmax=10):
    """Buy the cheapest next bit, one at a time, until none is affordable.

    g: positive gains, shape (N,). energy_budget >= 0, gap >= 1,
    bmax: bit cap per tone. Exact cost ties go to the lower tone index.
    Time O(N(B+1)) for B purchased bits; extra space O(N).
    """
    bits, costs, remaining, cap = initialize(g, energy_budget, gap, bmax)
    total_bits = 0

    while True:
        # 1. Tones already at the cap cannot take another bit.
        eligible = bits < cap
        if not np.any(eligible):
            stop_reason = "all_capped"
            break

        # 2. Scan every tone; argmin returns the first index on a tie.
        eligible_costs = np.where(eligible, costs, np.inf)
        i = int(np.argmin(eligible_costs))
        next_cost = float(eligible_costs[i])
        if next_cost > remaining:
            stop_reason = "budget_exhausted"
            break

        # 3. Pay the current cost, then double this tone's next-bit cost.
        remaining -= next_cost
        bits[i] += 1
        total_bits += 1
        costs[i] = next_cost * 2.0

    return AllocationResult(bits, remaining, total_bits, stop_reason)
