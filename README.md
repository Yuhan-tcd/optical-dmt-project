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
| Implementation control (scan in plain Python) | [`src/scan_python.py`](src/scan_python.py) |
| Channel generator | [`src/data.py`](src/data.py) |
| Timing and statistics | [`src/metrics.py`](src/metrics.py) |
| Experiment runner and figures | [`run_experiments.py`](run_experiments.py), [`make_figures.py`](make_figures.py) |
| Configurations | [`configs/`](configs) |
| Main results | [`results/final/`](results/final) |
| Implementation-control results | [`results/implementation/`](results/implementation) |
| Progress log | [`docs/progress.md`](docs/progress.md) |

## Model and interface

Choose integer bits per data subcarrier to maximize their sum, subject to a total
energy budget and a common per-tone bit cap:

```text
energy_i(b) = (gap / g_i) * (2**b - 1)
next_cost_i(b) = (gap / g_i) * 2**b
```

Call `allocate_scan`, `allocate_heap`, `allocate_heap_rebuild` or
`allocate_scan_python` with the same inputs: `(g, energy_budget, gap=1.0, bmax=10)`.

| Input | Meaning |
| --- | --- |
| `g` | Nonempty 1-D array of finite positive channel-to-noise ratios per unit transmitted energy |
| `energy_budget` | Finite nonnegative energy allowance |
| `gap` | SNR gap (linear, at least 1): how far uncoded QAM at the target error rate sits from capacity |
| `bmax` | Nonnegative integer bit cap per tone |

The experiments use gap = 9.8 dB (9.55 linear), the usual value for uncoded
QAM at a symbol error rate of about 1e-7, and bmax = 8 bits (256-QAM at most).
The budget is 1 energy unit per tone, which loads about 3 bits per tone on
average on these channels.

The result contains `bits`, `remaining_energy`, `total_bits` and `stop_reason`.
The reason is `all_capped` when every tone is full, or `budget_exhausted` when the
cheapest eligible bit is unaffordable; unused energy can remain.

Each round buys the cheapest eligible bit, takes the smaller index on exact ties,
pays its current cost, then doubles that tone's next-bit cost. With N tones and B
purchased bits, scan time is O(N(B+1)) and heap time is O(N + B log N); both
use O(N) additional space.

Buying the cheapest bit each round is optimal for this model. Each extra bit on
a tone costs twice the previous one, so a tone's costs only increase, and the
k cheapest bits overall can always be bought in order. Greedy buying therefore
reaches the largest bit count the budget allows, at the lowest energy for that
count. The tests confirm this against exhaustive search on 300 small cases.

DMT subcarriers sit at different electrical frequencies within one optical
signal, so `g_i = |H(f_i)|**2 / noise_i` varies with frequency through
bandwidth rolloff and dispersion notches (see [`src/data.py`](src/data.py)).
The channel is assumed known at the transmitter, and the budget is normalized
electrical-symbol energy.

## The change: priority-queue selection

Only step 2 of each round changes: finding the tone whose next bit is
cheapest. The baseline compares the next-bit costs of all N tones with
`np.argmin`, which takes Θ(N) time per round. The modification keeps one entry
per tone, a `(next cost, tone index)` tuple, in a binary min-heap. The cheapest
entry is at the top, so reading it takes O(1). After a purchase, only that
tone's entry is removed, and if the tone is still below the cap it goes back
in with its cost doubled, in O(log N). The cost model, buying rule, stopping
rule and floating-point operations are unchanged.

The two methods give identical results. Tuples compare by cost first and index
second, so an exact cost tie goes to the lower index, as with `np.argmin`. Both
methods also do the same subtractions and doublings in the same order, so on
the same machine the remaining energy matches to the last bit.

Both complexities were recorded with the heap implementation on 15 November:
O(N(B+1)) for the scan and O(N + B log N) for the heap. The expected trade-off
follows from them. The heap should be faster when many bits are bought on many
tones, and its advantage should grow with N. It should be slower when the
budget buys almost no bits (B = 0 or 1), because building the heap creates N
Python tuples, an O(N) setup that a near-empty loop cannot pay back. The
scan's setup is two small NumPy arrays.

The heap also uses more memory: about 124 bytes per tone against 16 bytes for
the scan, measured with `tracemalloc` at N = 16384
(`python -m examples.memory_check`). Both stay O(N).

The ablation `heap_rebuild` tests where the speed-up comes from. It still takes
the cheapest entry from the top of a heap, but after every purchase it rebuilds
the whole heap with `heapify` instead of the local pop and push. Turning the
change off entirely gives back the scan baseline. `heap_rebuild` turns off only
the local update, so comparing it with the heap separates the effect of the
data structure from the effect of updating one entry per round.

A second control, `scan_python`, asks a different question. The scan uses
NumPy, so its O(N) search runs in compiled code, while the heap allocator's
main loop is Python that calls `heapq` (whose push and pop are implemented in C
in CPython). `scan_python` is the same scan written as a Python loop, with the
same floating-point operations and tie rule. Comparing the heap with it
measures the gain of O(log N) selection when both methods run their main loop
in Python.

A priority queue is a standard data structure (Cormen et al., *Introduction to
Algorithms*, 4th ed., ch. 6; Python `heapq` documentation), and the Track D
brief suggests using one for bit loading. The scan baseline was committed on
its own on 14 November, before the heap was added on 15 November.

## Main results

On the test machine (see Setup), every heap and ablation run agreed exactly
with the scan, and every run stayed within budget. With the standard budget the
heap was faster than the scan at every size: 6.7× at N = 64, about 7–8× up
to N = 1024, then 15× at N = 4096 and 39× at N = 16384 (geometric mean of 20
paired cases; every 95% CI is narrower than ±0.3×). The early plateau is
larger than the complexity argument alone predicts. A likely explanation is
that at small N the fixed overhead of each NumPy call outweighs the O(N) search,
which takes over at larger N; these two costs were not timed separately.

The ablation was slower than the scan at N = 256 (0.36×) and N = 1024 (0.12×),
so the speed-up comes from updating one entry per round. In the stress sweep at
N = 16384, the heap ran at 0.02× the scan's speed with B = 0 and 0.04× with
B = 1, because its 1.2 ms setup dominates. With 0.001 N energy (B ≈ 664) it was
already 6.4× faster.

![Runtime and paired speed-up versus N](results/final/figures/runtime_vs_n.png)

Full numbers are in [`results/final/summary.csv`](results/final/summary.csv);
the stress and example figures are in
[`results/final/figures/`](results/final/figures).

The implementation control (separate run, fresh seed 4000, N = 16 to 4096)
is consistent with this explanation. The plain-Python scan was 4.4× faster than the
NumPy scan at N = 16 and 1.6× faster at N = 64, consistent with each NumPy
call costing more than a short Python loop. From N = 256 it was slower, down to 0.062× at
N = 4096. Against the plain-Python scan, the heap's speed-up grew from 1.4× at
N = 16 to 236× at N = 4096, while against the NumPy scan it grew only from 6.0×
to 14.7×. The heap's advantage grows with N against both scans and is much larger
against the plain-Python one, so NumPy's vectorized search hides part of the
gain of O(log N) selection. At N = 4096 the heap's speed-up over
the NumPy scan matched the main run (14.7× here, 15.0× there) on different
channels.

![Heap speed-up against the NumPy scan and the plain-Python scan](results/implementation/figures/implementation_control.png)

Full numbers are in
[`results/implementation/summary.csv`](results/implementation/summary.csv).

## Setup

Final experiments were run on a MacBook Air (Mac17,3, Apple M5, 16 GB RAM),
macOS 27.0.1 (arm64), with Python 3.12.14, NumPy 2.5.3 and Matplotlib 3.11.2.
The Mac was connected to AC power.

Get the code:

```sh
git clone https://github.com/Yuhan-tcd/optical-dmt-project.git
cd optical-dmt-project
```

Then create an environment with **either** conda or venv, from the repository
root.

With conda (Anaconda, Miniconda or Miniforge):

```sh
conda create -n optical-dmt python=3.12 -y
conda activate optical-dmt
python -m pip install -r requirements.txt
```

With Python's built-in venv:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and
`.venv\Scripts\Activate.ps1` instead (not tested).

Check the setup with `python -m unittest discover -s tests -v`; all 15 tests
should pass in a few seconds.

## Run the examples and tests

```sh
python -m examples.scan_demo
python -m examples.heap_demo
python -m examples.memory_check
python -m unittest discover -s tests -v
```

The examples print the allocation, remaining energy, total bits and stop reason
for small hand-computable cases. `memory_check` prints the working memory
per tone of the scan and the heap at N = 16384. The tests run every allocator check on the scan,
the heap, the ablation and the plain-Python scan: hand examples, budget boundary, ties, caps, invalid
inputs, unchanged input, an exhaustive optimum on tiny cases, and agreement on
random and generated channels with energy recomputed from the formula. They
also check the channel generator and the speed-up statistic. Each command
finishes in a few seconds.

## Reproduce the experiments

```sh
python run_experiments.py --config configs/smoke.json   # quick check, under 1 minute
python run_experiments.py --config configs/final.json   # full comparison, measured 189.8 seconds
python run_experiments.py --config configs/implementation.json   # implementation control, about 170 seconds
```

Each command ends by printing one line per size and budget condition: mean
bits, median scan and heap times, the heap's paired speed-up with its 95% CI,
and the share of cases where the heap matched the scan exactly. The
implementation run adds the heap's speed-up over the plain-Python scan.

The final command time above includes startup and figure generation on the
listed Mac. The runner records 189.2 seconds before plotting in `run_info.json`.

Each run writes to `results/<config name>/` (created automatically):

- `cases.csv`: one row per channel case and method, with bits, recomputed
  energy, feasibility, agreement with scan, median call time and setup time.
- `summary.csv`: per size, budget condition and method, with the paired
  speed-up versus scan and its 95% confidence interval. When the plain-Python
  scan was run, three more columns give the speed-up versus it.
- `representative.csv` and `run_info.json`: the example channel, the config,
  package versions, platform and pre-plotting run time.
- `figures/example_channel.png`, `figures/runtime_vs_n.png`,
  `figures/stress_budget.png` and, for the implementation run,
  `figures/implementation_control.png`, drawn only from the CSV files.
  `python make_figures.py results/final` redraws them; a figure is skipped
  when its data are not in the run.

`results/final/` and `results/implementation/` are committed; smoke and
validation outputs are ignored.

There is no interactive interface. All figures come from the saved CSV files
through `make_figures.py`, which `run_experiments.py` calls at the end.

Allocations are deterministic: the same config gives the same bits on every
run. On another operating system the channel values can differ in the last
floating-point digit, because maths libraries round differently, which moves
the remaining energy by about 1e-15 of the budget. Runtimes change between
machines and runs, so compare speed-up ratios rather than milliseconds.

## Experimental protocol

- **Data.** Each case is one synthetic channel: `g_i` from first-order rolloff,
  chromatic-dispersion power fading `eps + (1 - eps) cos^2(pi lambda^2 D L f^2 / c)`
  with a −30 dB synthetic notch floor, and Gaussian noise ripple in dB
  (standard deviation 1 dB), over a fixed 0–25 GHz band. Per case, f3dB ∈
  [8, 20] GHz, fibre length L ∈ [5, 40] km and low-frequency SNR ∈ [20, 30] dB
  are drawn at random. Gap 9.8 dB, bit cap 8. The example figure shows test
  case 0 at N = 256, fixed in the config before the run.
- **Splits.** Seeds are `[split, N, case]` with split 1000 for tests and smoke,
  2000 for validation, 3000 for the final test and 4000 for the implementation
  control. Bit loading has no trained
  parameters; the validation run only fixed the size grid, repeats, ablation
  limit and stress budgets (see the progress log) before any test channel ran.
- **Settings.** Main: N ∈ {64, 256, 1024, 4096, 16384} at 1 energy unit per
  tone, 20 paired cases each; the ablation runs for N ≤ 1024. Stress: N = 16384
  with budgets 0 (B = 0), exactly the cheapest first bit (B = 1), 0.001 N,
  0.01 N and 0.1 N. Implementation control: NumPy scan, plain-Python scan and
  heap at N ∈ {16, 64, 256, 1024, 4096}, 20 paired cases each, standard budget.
  Its sizes were chosen on validation channels and fixed in
  `configs/implementation.json` before seed 4000 was run.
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
- The model assumes the transmitter knows each `g_i` exactly and that the
  channel does not change. If the channel estimate is noisy or the link drifts,
  tones loaded close to their limit will exceed the target error rate; a real
  system would add a margin to the gap or re-run the loading.
- The tests show that the code implements this model correctly (exact
  agreement, exhaustive optimum, feasibility). They do not show that the model
  predicts the bit rate of a real optical link.
- Runtimes depend on the machine and on Python/NumPy overheads: the scan is
  vectorized NumPy, while the heap allocator is a Python loop that calls the
  standard-library `heapq` (implemented in C in CPython). The implementation
  control separates the two effects for N ≤ 4096; it does not cover a fully
  compiled allocator, which would change the constants again.
- When very few bits are bought, building the heap costs more than it saves.
- Speed-up ratios depend on the machine and Python version, so the numbers
  above hold for the listed Mac; the ranking of the methods is the result to
  compare.
- Timing pauses garbage collection, as Python's `timeit` does. The heap
  creates a new tuple every round, so with garbage collection running it would
  be slightly slower than measured.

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
- T. H. Cormen, C. E. Leiserson, R. L. Rivest and C. Stein, *Introduction to
  Algorithms*, 4th ed., MIT Press, 2022, ch. 6 (heaps and priority queues).
- [Python 3.12 heapq documentation](https://docs.python.org/3.12/library/heapq.html).

## Contribution and assistance declaration

I used Claude (Anthropic) and Codex (OpenAI) as AI assistants throughout this
project. They helped me write and review the code, tests and README. The report
was prepared with the help of Claude (Anthropic), which did the writing and the
layout; the choice of content, the experiments and the results are my own work.
I chose the paper and the modification (min-heap selection). At each stage I
asked the AI for suggestions based on the work done so far, and I chose the
final comparison experiment, the plain-Python scan control, myself. I checked
the small examples by hand, ran all final experiments on my Mac, checked the
results, and reviewed and committed the final changes. Commits shown with the
author "Claude" in the repository history were made by Claude on my
instructions.
