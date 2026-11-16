"""Ablation: keep heap selection but rebuild the whole heap after every bit.

This switches off only the local heap maintenance (heappop/heappush) of
allocate_heap. Each round costs time proportional to the number of remaining
candidates, as in the scan, so it shows how much of the speed-up comes from
updating one candidate instead of all of them.
"""

import heapq

from src.common import AllocationResult, initialize


def allocate_heap_rebuild(g, energy_budget, gap=1.0, bmax=10):
    """Same inputs, outputs and tie rule as allocate_heap.

    Time O(N(B+1)) for B purchased bits; extra space O(N).
    """
    bits, costs, remaining, cap = initialize(g, energy_budget, gap, bmax)
    heap = [(float(cost), i) for i, cost in enumerate(costs)] if cap > 0 else []
    heapq.heapify(heap)
    total_bits = 0
    stop_reason = "all_capped"

    while heap:
        next_cost, i = heap[0]
        if next_cost > remaining:
            stop_reason = "budget_exhausted"
            break

        remaining -= next_cost
        bits[i] += 1
        total_bits += 1

        # Change the top candidate in place (or drop it at the cap), then
        # rebuild the whole heap instead of sifting one entry.
        if bits[i] < cap:
            heap[0] = (next_cost * 2.0, i)
        else:
            heap[0] = heap[-1]
            heap.pop()
        heapq.heapify(heap)

    return AllocationResult(bits, remaining, total_bits, stop_reason)
