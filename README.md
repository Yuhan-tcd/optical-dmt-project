# Optical DMT bit allocation: scan versus min-heap

Course Track D project (EEP55C36) by Yuhan Su, based on J. Campello, *Practical
Bit Loading for DMT* (ICC 1999). The baseline is the discrete marginal-energy
(greedy) bit loading core, which **scans** all subcarriers each round to find
the cheapest next bit. The modification replaces the scan with a **min-heap**
priority queue, so each round only updates the tone that was just loaded. Both
give exactly the same allocation; the change targets runtime. The channels are
synthetic optical intensity-modulated, directly detected (IM/DD) DMT links.

| What | Where |
| --- | --- |
| Baseline (scan) | [`src/scan_allocator.py`](src/scan_allocator.py) |
| Modification (heap) | [`src/heap_allocator.py`](src/heap_allocator.py) |
| Ablation (heap, full rebuild each round) | [`src/ablation.py`](src/ablation.py) |
| Channel generator | [`src/data.py`](src/data.py) |
| Timing and statistics | [`src/metrics.py`](src/metrics.py) |
| Experiment runner and figures | [`run_experiments.py`](run_experiments.py), [`make_figures.py`](make_figures.py) |
| Configurations | [`configs/`](configs) |
| Main results | [`results/final/`](results/final) |
| Progress log | [`docs/progress.md`](docs/progress.md) |

## Setup

Final experiments were run on a MacBook Air (Mac17,3, Apple M5, 16 GB RAM),
macOS 27.0.1 (arm64), with Python 3.12.14, NumPy 2.5.3 and Matplotlib 3.11.2.
The Mac was connected to AC power. Run from the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the examples and tests

```sh
python -m examples.scan_demo
python -m examples.heap_demo
python -m unittest discover -s tests -v
```

The examples print the allocation, remaining energy, total bits and stop reason
for small hand-computable cases. The tests run every allocator check on scan,
heap and the ablation: hand examples, budget boundary, ties, caps, invalid
inputs, unchanged input, an exhaustive optimum on tiny cases, and agreement on
random and generated channels with energy recomputed from the formula. They
also check the channel generator and the speed-up statistic. Each command
finishes in a few seconds.

## Reproduce the experiments

```sh
python run_experiments.py --config configs/smoke.json   # quick check, under 1 minute
python run_experiments.py --config configs/final.json   # full comparison, measured 189.8 seconds
```

The final command time above includes startup and figure generation on the
listed Mac. The runner records 189.2 seconds before plotting in `run_info.json`.

Each run writes to `results/<config name>/` (created automatically):

- `cases.csv`: one row per channel case and method, with bits, recomputed
  energy, feasibility, agreement with scan, median call time and setup time.
- `summary.csv`: per size, budget condition and method, with the paired
  speed-up versus scan and its 95% confidence interval.
- `representative.csv` and `run_info.json`: the example channel, the config,
  package versions, platform and pre-plotting run time.
- `figures/example_channel.png`, `figures/runtime_vs_n.png`,
  `figures/stress_budget.png`, drawn only from the CSV files.
  `python make_figures.py results/final` redraws them.

Only `results/final/` is committed; smoke and validation outputs are ignored.

## Experimental protocol

- **Data.** Each case is one synthetic channel: `g_i` from first-order rolloff,
  chromatic-dispersion power fading `eps + (1 - eps) cos^2(pi lambda^2 D L f^2 / c)`
  with a −30 dB synthetic notch floor, and Gaussian noise ripple in dB
  (standard deviation 1 dB), over a fixed 0–25 GHz band. Per case, f3dB ∈ [8, 20] GHz, fibre length L ∈ [5, 40] km and
  low-frequency SNR ∈ [20, 30] dB are drawn at random. Gap 9.8 dB, bit cap 8.
- **Splits.** Seeds are `[split, N, case]` with split 1000 for tests and smoke,
  2000 for validation and 3000 for the final test. Bit loading has no trained
  parameters; the validation run only fixed the size grid, repeats, ablation
  limit and stress budgets (see the progress log) before any test channel ran.
- **Settings.** Main: N ∈ {64, 256, 1024, 4096, 16384} at 1 energy unit per
  tone, 20 paired cases each; the ablation runs for N ≤ 1024. Stress: N = 16384
  with budgets 0 (B = 0), exactly the cheapest first bit (B = 1), 0.001 N,
  0.01 N and 0.1 N.
- **Metrics.** Primary: paired speed-up `t_scan / t_method` per case (larger is
  better), reported as a geometric mean with a 95% bootstrap CI over whole
  cases (10,000 resamples). Also: agreement with scan (bits, remaining energy,
  stop reason), achieved bits, budget feasibility from the energy formula, and
  setup time on its own.
- **Timing.** Median of 5 calls after 1 warm-up, garbage collection paused,
  method order rotated between cases. Correctness checks run outside the timed
  calls. The full call includes input checks and setup; setup is also timed
  separately.

## Limitations

- Synthetic channels with ideal channel knowledge; no waveforms, clipping,
  fibre nonlinearity or BER. Total bits are an allocation measure, not Gb/s.
- Runtimes depend on the machine and on Python/NumPy overheads: the scan is
  vectorized NumPy, the heap is pure Python `heapq`. At small N the scan's
  per-round cost is mostly fixed NumPy call overhead, not the O(N) search.
- When very few bits are bought, building the heap costs more than it saves.

## Model and interface

Choose integer bits per data subcarrier to maximize their sum, subject to a total
energy budget and a common per-tone bit cap:

```text
energy_i(b) = (gap / g_i) * (2**b - 1)
next_cost_i(b) = (gap / g_i) * 2**b
```

Call `allocate_scan`, `allocate_heap` or `allocate_heap_rebuild` with the same
inputs: `(g, energy_budget, gap=1.0, bmax=10)`.

| Input | Meaning |
| --- | --- |
| `g` | Nonempty 1-D array of finite positive channel-to-noise ratios per unit transmitted energy |
| `energy_budget` | Finite nonnegative energy allowance |
| `gap` | Model gap parameter, at least 1 |
| `bmax` | Nonnegative integer bit cap per tone |

The result contains `bits`, `remaining_energy`, `total_bits` and `stop_reason`.
The reason is `all_capped` when every tone is full, or `budget_exhausted` when the
cheapest eligible bit is unaffordable; unused energy can remain.

Each round buys the cheapest eligible bit, takes the smaller index on exact ties,
pays its current cost, then doubles that tone's next-bit cost. With N tones and B
purchased bits, scan time is O(N(B+1)). The heap maintains `(cost, index)`
candidates with time O(N + B log N); both use O(N) additional space.

## Optical assumptions

DMT subcarriers occupy different electrical modulation frequencies within an
optical signal. The simplified equivalent channel uses
`g_i = abs(H_eq(f_i))**2 / noise_variance_i`, allowing frequency rolloff or local
dips. Inputs are synthetic; N counts data subcarriers and the budget is normalized
electrical-symbol energy. Full waveforms, clipping, fibre nonlinearity and BER
are outside this model. Total bits are an allocation measure, not a measured Gb/s rate.

## References

- J. Campello, *Practical Bit Loading for DMT*, ICC 1999, pp. 801–805.
  [DOI](https://doi.org/10.1109/ICC.1999.765384). Bit-loading background; this project
  uses a simplified course scan baseline, not Campello's complete fast method.
- N. Eiselt et al., *Performance Comparison of 112-Gb/s DMT, Nyquist PAM4, and
  Partial-Response PAM4 for Future 5G Ethernet-Based Fronthaul Architecture*, 2018.
  [DOI](https://doi.org/10.1109/JLT.2018.2790579). Optical background.
- Y. Zhu, X. Miao, Q. Wu, L. Yin, and W. Hu, *Imbalanced Mach-Zehnder
  Modulator for Fading Suppression in Dispersion-Uncompensated Direct Detection
  System*, Electronics 10(22), 2866 (2021).
  [DOI](https://doi.org/10.3390/electronics10222866). Section 2.1, Eq. (4), gives
  the small-signal IM/DD response `H1(f) = 2*cos(pi*lambda**2*D*L*f**2/c)`.
  Squaring its DC-normalized magnitude gives the dispersion `cos²` power
  factor used in this project.
- [Python 3.12 heapq documentation](https://docs.python.org/3.12/library/heapq.html).

## Contribution and assistance declaration

*To be written by the author.*
