"""Modification: replace the full scan with a min-heap of next-bit costs.

The buying rule is unchanged; only the way the cheapest tone is found differs.
Uses Python's heapq: https://docs.python.org/3.12/library/heapq.html
"""

import heapq

from src.common import AllocationResult, initialize


def setup_heap(g, energy_budget, gap, bmax):
    """Check inputs and build the heap of (first-bit cost, index), one per tone.

    Returns bits (N,), the heap list, the budget and the cap. Shared by
    allocate_heap and the ablation, and timed on its own in the experiments.
    """
    bits, costs, remaining, cap = initialize(g, energy_budget, gap, bmax)
    heap = [(float(cost), i) for i, cost in enumerate(costs)] if cap > 0 else []
    heapq.heapify(heap)
    return bits, heap, remaining, cap


def allocate_heap(g, energy_budget, gap=1.0, bmax=10):
    """Same inputs and outputs as allocate_scan, using a priority queue.

    The heap holds one (next cost, tone index) entry per tone below the cap,
    so exact cost ties also go to the lower index.
    Time O(N + B log N) for B purchased bits; extra space O(N).
    """
    bits, heap, remaining, cap = setup_heap(g, energy_budget, gap, bmax)
    total_bits = 0
    stop_reason = "all_capped"

    while heap:
        # 1. The cheapest candidate is at the top of the heap.
        next_cost, i = heap[0]
        if next_cost > remaining:
            stop_reason = "budget_exhausted"
            break

        # 2. Buy one bit for tone i.
        heapq.heappop(heap)
        remaining -= next_cost
        bits[i] += 1
        total_bits += 1

        # 3. Put tone i back with its doubled cost unless it reached the cap.
        if bits[i] < cap:
            heapq.heappush(heap, (next_cost * 2.0, i))

    return AllocationResult(bits, remaining, total_bits, stop_reason)
