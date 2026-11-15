# Optical DMT bit allocation: scan versus min-heap

Course Track D project by Yuhan Su. The project compares a full scan and a
min-heap for greedy bit allocation under an energy budget, with a synthetic
optical discrete multitone (DMT) model as the communication context.

The scan and heap implementations, correctness tests and examples are available.
Comparison experiments are the next stage.

## Setup

Use Python 3.12; the local reference is Python 3.12.14 on macOS arm64.
Run these commands from the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
python scripts/check_environment.py
```

If your interpreter has a different name, use it in the first command. Select
`.venv/bin/python` in Cursor or VS Code. The checker verifies the pinned packages
and saves an installation-check PNG under `.local/environment-check/`.

## Run the example and tests

```sh
python -m examples.scan_demo
python -m examples.heap_demo
python -m unittest discover -s tests -p 'test_*.py' -v
```

The examples print the allocation, remaining energy, total bits and stop reason.
The heap example compares both methods on the two three-tone hand calculations.
The 33 tests cover both implementations, including 300 tiny exhaustive cases per
method, budget boundaries, ties, caps and exact agreement of all four outputs.
The GitHub workflow runs environment checks, these tests and both examples.

- `src/allocators.py`: scan allocation loop.
- `src/heap_allocator.py`: heap allocation loop.
- `src/common.py`: input checks, initialization and result fields.
- `tests/test_scan.py` and `tests/test_heap.py`: correctness and consistency checks.
- `examples/scan_demo.py` and `examples/heap_demo.py`: runnable examples.

## Model and interface

Choose integer bits per data subcarrier to maximize their sum, subject to a total
energy budget and a common per-tone bit cap:

```text
energy_i(b) = (gap / g_i) * (2**b - 1)
next_cost_i(b) = (gap / g_i) * 2**b
```

Call `allocate_scan(g, energy_budget, gap=1.0, bmax=10)` or
`allocate_heap(g, energy_budget, gap=1.0, bmax=10)` with the same inputs.

| Input | Meaning |
| --- | --- |
| `g` | Nonempty 1-D array of finite positive channel-to-noise ratios per unit transmitted energy |
| `energy_budget` | Finite nonnegative energy allowance |
| `gap` | Finite model gap parameter, at least 1 |
| `bmax` | Nonnegative integer bit cap per tone |

The result contains `bits`, `remaining_energy`, `total_bits` and `stop_reason`.
The reason is `all_capped` when every tone is full, or `budget_exhausted` when the
cheapest eligible bit is unaffordable; unused energy can remain.

Each round buys the cheapest eligible bit, takes the smaller index on exact ties,
pays its current cost, then doubles that tone's next-bit cost. With N tones and B
purchased bits, scan time is O(N(B+1)). The heap maintains `(cost, index)`
candidates with time O(N+B log(N+1)); both use O(N) additional space.
Complete-call timings will include initialization.

## Optical assumptions

DMT subcarriers occupy different electrical modulation frequencies within an
optical signal. The simplified equivalent channel uses
`g_i = abs(H_eq(f_i))**2 / noise_variance_i`, allowing frequency rolloff or local
dips. Inputs are synthetic; N counts data subcarriers and the budget is normalized
electrical-symbol energy. Full waveforms, clipping, fibre nonlinearity and BER
are outside this model. Total bits are an allocation measure, not a measured Gb/s rate.

## References and project records

- J. Campello, *Practical Bit Loading for DMT*, ICC 1999, pp. 801–805.
  [DOI](https://doi.org/10.1109/ICC.1999.765384). Bit-loading background; this project
  uses a simplified course scan baseline, not Campello's complete fast method.
- N. Eiselt et al., *Performance Comparison of 112-Gb/s DMT, Nyquist PAM4, and
  Partial-Response PAM4 for Future 5G Ethernet-Based Fronthaul Architecture*, 2018.
  [DOI](https://doi.org/10.1109/JLT.2018.2790579). Optical background.
- [Python 3.12 heapq documentation](https://docs.python.org/3.12/library/heapq.html).

[Source records](docs/IMPORTS.json) document code provenance.

To finish: experiments, report and required contribution/assistance declaration.
