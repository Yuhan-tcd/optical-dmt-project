"""Replace full scanning with a min-heap; keep the same buying rule. (最小堆)

Uses generic primitives: https://docs.python.org/3.12/library/heapq.html
"""

import heapq

from src.common import AllocationResult, initialize


def _initialize_heap(g, energy_budget, gap, bmax):
    """Build shared state and one heap of (next cost, index). (建堆)"""
    bits, costs, remaining, cap = initialize(g, energy_budget, gap, bmax)
    # A zero cap means no tone may carry a bit. (零上限无候选)
    candidates = [(float(cost), i) for i, cost in enumerate(costs)] if cap else []
    heapq.heapify(candidates)  # Build once, not again each round. (一次建堆)
    return bits, candidates, remaining, cap


def allocate_heap(g, energy_budget, gap=1.0, bmax=10):
    """Return the same four fields as allocate_scan using a priority queue.

    One candidate per uncapped tone; exact ties favor the smaller index.
    Time O(N+B log(N+1)), space O(N), including setup. (堆顶与局部更新)
    """
    bits, candidates, remaining, cap = _initialize_heap(g, energy_budget, gap, bmax)
    total_bits = 0
    stop_reason = "all_capped"

    while candidates:
        # 1. Read the cheapest candidate without removing it. (查看堆顶)
        next_cost, i = candidates[0]
        if next_cost > remaining:
            stop_reason = "budget_exhausted"
            break

        # 2. Remove the old entry, then buy one bit. (取出与购买)
        heapq.heappop(candidates)
        remaining -= next_cost
        bits[i] += 1
        total_bits += 1
        updated_cost = next_cost * 2.0

        # 3. Put back only this tone's new candidate, if still below cap.
        if bits[i] < cap:  # Capped tones leave the heap. (未达上限才放回)
            heapq.heappush(candidates, (updated_cost, i))

    return AllocationResult(bits, remaining, total_bits, stop_reason)
