"""Memory of the scan and heap working state per tone.

Run from the repository root: python -m examples.memory_check

Measures, with tracemalloc, the memory that each method keeps alive during
its loop: the bits and costs arrays for the scan, the bits array and the heap
of (cost, index) tuples for the heap. Both are O(N); this prints the constant.
"""

import tracemalloc

from src.common import initialize
from src.data import db_to_ratio, make_channel
from src.heap_allocator import setup_heap

N = 16384
GAP = db_to_ratio(9.8)
BMAX = 8
CHANNEL = {"max_freq_ghz": 25.0, "f3db_ghz": [8.0, 20.0], "fibre_km": [5.0, 40.0],
           "snr0_db": [20.0, 30.0], "notch_floor_db": 30.0, "noise_ripple_db": 1.0}


def state_bytes(build, g):
    """Bytes still allocated after build(g, ...) returns its working state."""
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    state = build(g, float(N), GAP, BMAX)
    after = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    del state
    return after - before


def main():
    g, _ = make_channel(N, [1000, N, 0], CHANNEL)
    for name, build in (("Scan", initialize), ("Heap", setup_heap)):
        total = state_bytes(build, g)
        print(f"{name}: {total / N:6.1f} bytes per tone ({total / 1024:.0f} KiB at N = {N})")


if __name__ == "__main__":
    main()
