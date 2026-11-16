# Progress log

## 14 Nov 2026 — scan baseline
Implemented the greedy marginal-energy scan, hand examples and an exhaustive
optimum check on tiny cases.

## 15 Nov 2026 — heap modification
Replaced the full scan with a min-heap of (next cost, index); same buying rule
and tie rule. Tests check that scan and heap give identical results. Later the
same day: simplified input checks and tests and removed setup tooling that the
project did not need.

## 16 Nov 2026 — data, ablation and experiment protocol
- Synthetic optical IM/DD channels (`src/data.py`): rolloff, dispersion notches
  with a synthetic −30 dB floor, small noise ripple. Fixed 0–25 GHz band.
- Ablation `heap_rebuild`: heap selection, but a full `heapify` after every bit
  instead of local `heappop`/`heappush` maintenance.
- Split seeds: tests/smoke 1000, validation 2000, final test 3000.
- Validation run (`configs/validation.json`, 10 cases per setting) was used only
  to fix the protocol, before any test channel was run:
  - heap-rebuild takes about 2 s per call at N = 4096, so the ablation is limited
    to N ≤ 1024 (64, 256, 1024 already show the trend);
  - the stress budget 1.0 N repeats the main run at N = 16384, so it is reused
    from there; 4.0 N was dropped to keep the final run near 5 minutes; 0.001 N
    was added to locate where the heap starts to win;
  - repeats = 5 after one warm-up, 20 paired cases per setting.
- Protocol fixed in `configs/final.json` before running the test split.
