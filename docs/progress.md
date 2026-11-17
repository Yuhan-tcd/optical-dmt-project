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
- Validation run (`configs/validation.json`, 10 cases per setting, on a cloud
  Linux machine during development) was used only to fix the protocol, before
  any test channel was run:
  - heap-rebuild takes about 2 s per call at N = 4096, so the ablation is limited
    to N ≤ 1024 (64, 256, 1024 already show the trend);
  - the stress budget 1.0 N repeats the main run at N = 16384, so it is reused
    from there; 4.0 N was dropped to keep the final run near 5 minutes; 0.001 N
    was added to locate where the heap starts to win;
  - repeats = 5 after one warm-up, 20 paired cases per setting.
- Protocol fixed in `configs/final.json` before running the test split.
- Final test run on the MacBook Air listed in the README (`configs/final.json`,
  committed in 7992bb6). Every heap and ablation run matched the scan exactly.
  Heap speed-up over the scan: 6.7× at N = 64 and 39× at N = 16384; ablation
  0.12× at N = 1024; heap 0.02× with B = 0 and 0.04× with B = 1.
  Unexpected result: the heap was already about 7× faster at N = 64, because
  the scan's per-round time at small N is mostly NumPy call overhead.
- README reorganized: model and optimality argument, the change with its
  expected trade-off and attribution, and a summary of the main results.

## 17 Nov 2026 — review fixes
- README: meaning and chosen values of gap, bmax and budget; the known-channel
  assumption and when it fails; the difference between code correctness and
  model validity; no interactive interface.
- `run_experiments.py` now prints a short comparison table at the end. This
  only adds output; the committed final results are unchanged.
- Docstrings for the remaining helper functions.

## 17 Nov 2026 — implementation control
- Added `scan_python` (`src/scan_python.py`): the baseline scan with a plain
  Python loop for the search. The heap is plain Python too, so comparing the
  two separates O(log N) selection from NumPy-versus-Python constant costs.
- Supplementary experiment `configs/implementation.json` on a fresh split
  (seed 4000, never used before): N ∈ {16, 64, 256, 1024, 4096}, 20 paired
  cases, no stress or ablation. Sizes were chosen by timing a few validation
  channels (seed 2000): N = 16 shows where NumPy's per-call cost exceeds the
  scan itself, and N = 16384 is left out because the plain-Python scan takes
  tens of seconds per call there. Fixed before running seed 4000.
- Expected from the validation timing: the plain-Python scan beats the NumPy
  scan at N = 16, and the heap's speed-up over it grows steadily with N.
- The original `results/final` run is unchanged.
- First run of the implementation config used Python 3.14 by mistake: the
  project `.venv` had been created at an older folder path, so activating it
  fell back to another Python. The venv was rebuilt with Python 3.12.14 and
  the config was run again unchanged; only that run is committed.
- Result (`results/implementation`): every run matched the NumPy scan. The
  plain-Python scan was 4.4× faster than the NumPy scan at N = 16 and 1.6× at
  N = 64, then slower from N = 256 (0.48×) to N = 4096 (0.062×). The heap's
  speed-up over the plain-Python scan rose from 1.4× at N = 16 to 236× at
  N = 4096, against 6.0× to 14.7× over the NumPy scan.
