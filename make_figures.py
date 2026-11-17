"""Make the three report figures from saved CSV results.

Usage: python make_figures.py results/final
Writes figures/example_channel.png, figures/runtime_vs_n.png and
figures/stress_budget.png inside that results directory, and
figures/implementation_control.png when the plain-Python scan was run. Each
figure is skipped when its data are not in the results. Every plotted number
is read from the CSV files written by run_experiments.py.
"""

import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")  # Save files only; no window.
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"scan": "#2a78d6", "heap": "#eb6834", "heap_rebuild": "#1baf7a",
          "scan_python": "#c2408f"}
MARKERS = {"scan": "o", "heap": "s", "heap_rebuild": "^", "scan_python": "D"}
LABELS = {"scan": "scan (baseline)", "heap": "heap (modified)",
          "heap_rebuild": "heap-rebuild (ablation)",
          "scan_python": "scan, plain Python (control)"}
TEXT = "#52514c"


def read_csv(path):
    """Return the rows of a CSV file as a list of dicts (values are strings)."""
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def style(axis):
    """Light grid, no top/right frame, grey tick labels."""
    axis.grid(True, color="#e4e3df", linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=TEXT)


def example_figure(out, rows):
    """g in dB and allocated bits per subcarrier for the representative channel.

    rows: representative.csv rows (freq_ghz, g_db, bits). Saves example_channel.png.
    """
    f = [float(r["freq_ghz"]) for r in rows]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True,
                                      layout="constrained")
    top.plot(f, [float(r["g_db"]) for r in rows], color=COLORS["scan"], linewidth=1.5)
    top.set_ylabel("g (dB)")
    top.set_title(f"Representative test channel, N = {len(rows)} (synthetic)", loc="left")
    bottom.bar(f, [int(r["bits"]) for r in rows], width=f[0] * 0.8, color=COLORS["heap"])
    bottom.set_ylabel("Allocated bits")
    bottom.set_xlabel("Subcarrier frequency (GHz)")
    for axis in (top, bottom):
        style(axis)
    fig.savefig(out / "example_channel.png", dpi=150)
    plt.close(fig)


def runtime_figure(out, summary):
    """Median call time and paired speed-up (with 95% CI) versus N, main run.

    summary: summary.csv rows. Saves runtime_vs_n.png.
    """
    main = [r for r in summary if r["experiment"] == "main"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method in COLORS:
        rows = sorted((r for r in main if r["method"] == method), key=lambda r: int(r["n"]))
        if not rows:
            continue
        n = [int(r["n"]) for r in rows]
        left.plot(n, [float(r["median_call_s"]) * 1e3 for r in rows], color=COLORS[method],
                  marker=MARKERS[method], markersize=8, linewidth=2, label=LABELS[method])
        if method != "scan":
            speed = [float(r["speedup_vs_scan"]) for r in rows]
            low = [s - float(r["speedup_ci_low"]) for s, r in zip(speed, rows)]
            high = [float(r["speedup_ci_high"]) - s for s, r in zip(speed, rows)]
            right.errorbar(n, speed, yerr=[low, high], color=COLORS[method],
                           marker=MARKERS[method], markersize=8, linewidth=2, capsize=4,
                           label=LABELS[method])
    left.set(xscale="log", yscale="log", xlabel="Number of subcarriers N",
             ylabel="Median time per call (ms)")
    left.set_title("Runtime, including setup", loc="left")
    left.legend(frameon=False)
    right.axhline(1.0, color=TEXT, linewidth=1, linestyle="--")
    right.set(xscale="log", yscale="log", xlabel="Number of subcarriers N",
              ylabel="Speed-up vs scan (×)")
    right.set_title("Paired speed-up, geometric mean ± 95% CI", loc="left")
    right.legend(frameon=False)
    for axis in (left, right):
        style(axis)
    fig.savefig(out / "runtime_vs_n.png", dpi=150)
    plt.close(fig)


def stress_figure(out, summary):
    """Heap speed-up versus budget at the stress size, with 95% CI.

    summary: summary.csv rows; the standard-budget point comes from the main
    run at the same N. Saves stress_budget.png.
    """
    rows = [r for r in summary if r["experiment"] == "stress" and r["method"] == "heap"]
    if not rows:
        return
    # The standard budget (1 unit per tone) at the same N comes from the main run.
    rows += [r for r in summary if r["experiment"] == "main" and r["method"] == "heap"
             and r["n"] == rows[0]["n"] and r not in rows]
    x = range(len(rows))
    speed = [float(r["speedup_vs_scan"]) for r in rows]
    low = [s - float(r["speedup_ci_low"]) for s, r in zip(speed, rows)]
    high = [float(r["speedup_ci_high"]) - s for s, r in zip(speed, rows)]
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    axis.errorbar(x, speed, yerr=[low, high], color=COLORS["heap"], marker="s",
                  markersize=8, linewidth=2, capsize=4)
    axis.axhline(1.0, color=TEXT, linewidth=1, linestyle="--")
    axis.text(len(rows) - 0.5, 1.0, "scan = heap", color=TEXT, va="bottom", ha="right")
    names = {"zero": "0", "one_bit": "1 bit"}
    axis.set_xticks(list(x), [f"{names.get(r['condition'], r['condition'] + 'N')}\n"
                              f"B≈{float(r['mean_bits']):.0f}" for r in rows])
    axis.set(yscale="log", xlabel="Energy budget (mean purchased bits B below)",
             ylabel="Heap speed-up vs scan (×)")
    axis.set_title(f"Stress: budget sweep at N = {rows[0]['n']}", loc="left")
    style(axis)
    fig.savefig(out / "stress_budget.png", dpi=150)
    plt.close(fig)


def implementation_figure(out, summary):
    """NumPy scan, plain-Python scan and heap: time and heap speed-ups versus N.

    summary: summary.csv rows. Saves implementation_control.png. Skipped when
    the plain-Python scan was not run.
    """
    main = [r for r in summary if r["experiment"] == "main"]
    if not any(r["method"] == "scan_python" for r in main):
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method in ("scan", "scan_python", "heap"):
        rows = sorted((r for r in main if r["method"] == method), key=lambda r: int(r["n"]))
        left.plot([int(r["n"]) for r in rows],
                  [float(r["median_call_s"]) * 1e3 for r in rows], color=COLORS[method],
                  marker=MARKERS[method], markersize=8, linewidth=2, label=LABELS[method])
    heap = sorted((r for r in main if r["method"] == "heap"
                   and r["speedup_vs_scan_python"] != "NA"), key=lambda r: int(r["n"]))
    n = [int(r["n"]) for r in heap]
    for reference, key, low, high in (("scan", "speedup_vs_scan", "speedup_ci_low",
                                       "speedup_ci_high"),
                                      ("scan_python", "speedup_vs_scan_python",
                                       "python_ci_low", "python_ci_high")):
        speed = [float(r[key]) for r in heap]
        right.errorbar(n, speed, yerr=[[s - float(r[low]) for s, r in zip(speed, heap)],
                                       [float(r[high]) - s for s, r in zip(speed, heap)]],
                       color=COLORS[reference], marker=MARKERS[reference], markersize=8,
                       linewidth=2, capsize=4, label=f"heap vs {LABELS[reference]}")
    left.set(xscale="log", yscale="log", xlabel="Number of subcarriers N",
             ylabel="Median time per call (ms)")
    left.set_title("Runtime, including setup", loc="left")
    left.legend(frameon=False)
    right.axhline(1.0, color=TEXT, linewidth=1, linestyle="--")
    right.set(xscale="log", yscale="log", xlabel="Number of subcarriers N",
              ylabel="Heap speed-up (×)")
    right.set_title("Heap speed-up by reference, ± 95% CI", loc="left")
    right.legend(frameon=False)
    for axis in (left, right):
        style(axis)
    fig.savefig(out / "implementation_control.png", dpi=150)
    plt.close(fig)


def make_figures(out):
    """Draw all three figures from the CSV files in results directory `out`."""
    out = Path(out)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    summary = read_csv(out / "summary.csv")
    if (out / "representative.csv").exists():
        example_figure(figures, read_csv(out / "representative.csv"))
    runtime_figure(figures, summary)
    stress_figure(figures, summary)
    implementation_figure(figures, summary)


if __name__ == "__main__":
    make_figures(sys.argv[1])
