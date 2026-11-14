"""Course full-scan baseline; not Campello's complete fast method. (扫描法)"""

import numpy as np

from src.common import AllocationResult, initialize


def allocate_scan(g, energy_budget, gap=1.0, bmax=10):
    """Buy the cheapest eligible next bit under a total energy budget.

    g: positive gains (N,); gap>=1; budget>=0; bmax: integer cap.
    Returns AllocationResult without changing g. Exact ties favor low indices.
    Time O(N(B+1)), space O(N); B is the purchased bit count.
    """
    bits, costs, remaining, cap = initialize(g, energy_budget, gap, bmax)
    total_bits = 0

    while True:
        # 1. Exclude tones that already reached their bit cap. (检查上限)
        eligible = bits < cap
        if not np.any(eligible):
            stop_reason = "all_capped"
            break

        # 2. Scan every position; argmin takes the first exact tie. (找最小值)
        eligible_costs = np.where(eligible, costs, np.inf)
        i = int(np.argmin(eligible_costs))
        next_cost = float(eligible_costs[i])
        if next_cost > remaining:
            stop_reason = "budget_exhausted"
            break

        # 3. Pay BEFORE doubling this tone's next-bit cost. (购买再更新)
        remaining -= next_cost
        bits[i] += 1
        total_bits += 1
        costs[i] = next_cost * 2.0

    return AllocationResult(bits, remaining, total_bits, stop_reason)
