"""Generate channels, run all methods, save CSV results and figures.

Usage, from the repository root:
    python run_experiments.py --config configs/smoke.json

Outputs go to results/<config name>/ (created automatically):
    cases.csv           one row per channel case and method
    summary.csv         per size/budget condition and method, with speed-up CIs
    representative.csv  g and bits of one channel, for the example figure (if set)
    run_info.json       config, versions, machine and run time
    figures/*.png       made from the CSV files by make_figures.py
"""

import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import time

import matplotlib
import numpy as np

from make_figures import make_figures
from src.ablation import allocate_heap_rebuild
from src.common import initialize
from src.data import case_seed, db_to_ratio, make_channel, subcarrier_frequencies
from src.heap_allocator import allocate_heap, setup_heap
from src.metrics import energy_used, median_time, paired_speedup
from src.scan_allocator import allocate_scan
from src.scan_python import allocate_scan_python

# method name -> (full allocator, setup step timed on its own)
METHODS = {
    "scan": (allocate_scan, initialize),
    "heap": (allocate_heap, setup_heap),
    "heap_rebuild": (allocate_heap_rebuild, setup_heap),
    "scan_python": (allocate_scan_python, initialize),
}


def budget_for(condition, g, gap, n):
    """Energy budget for a condition: a number means that many units per tone.

    "zero" gives B = 0 purchased bits; "one_bit" equals the cheapest first-bit
    cost, so exactly one bit is bought (the next one costs twice as much).
    """
    if condition == "zero":
        return 0.0
    if condition == "one_bit":
        return float(np.min(gap / g))
    return float(condition) * n


def run_case(experiment, n, case, condition, methods, config, gap):
    """Run every method on one channel; return one result row per method."""
    seed = case_seed(config["split_seed"], n, case)
    g, params = make_channel(n, seed, config["channel"])
    budget = budget_for(condition, g, gap, n)
    args = (g, budget, gap, config["bmax"])

    # Correctness outside the timed calls.
    results = {name: METHODS[name][0](*args) for name in methods}
    scan = results["scan"]

    # Rotate the method order from case to case so no method is always first.
    shift = case % len(methods)
    timings = {}
    for name in methods[shift:] + methods[:shift]:
        allocate, setup = METHODS[name]
        timings[name] = (median_time(allocate, args, config["repeats"], config["warmup"]),
                         median_time(setup, args, config["repeats"], config["warmup"]))

    rows = []
    for name in methods:
        result = results[name]
        used = energy_used(g, result.bits, gap)
        call_s, setup_s = timings[name]
        rows.append({
            "experiment": experiment, "n": n, "case": case, "condition": condition,
            "seed": "-".join(map(str, seed)), "fibre_km": round(params["fibre_km"], 3),
            "f3db_ghz": round(params["f3db_ghz"], 3), "snr0_db": round(params["snr0_db"], 3),
            "method": name, "budget": budget, "total_bits": result.total_bits,
            "energy_used": used, "remaining_energy": result.remaining_energy,
            "feasible": used <= budget + 1e-12 * max(budget, 1.0),
            "stop_reason": result.stop_reason,
            "agrees_with_scan": (np.array_equal(result.bits, scan.bits)
                                 and result.remaining_energy == scan.remaining_energy
                                 and result.stop_reason == scan.stop_reason),
            "call_s": call_s, "setup_s": setup_s,
            "call_per_bit_s": call_s / result.total_bits if result.total_bits else "NA",
        })
    return rows


def summarize(rows, config):
    """One summary row per (experiment, n, condition, method).

    Speed-ups are paired against the NumPy scan; when the plain-Python scan was
    also run, every method gets a second speed-up against it.
    """
    groups = {}
    for row in rows:
        groups.setdefault((row["experiment"], row["n"], row["condition"]), []).append(row)
    summary = []
    for (experiment, n, condition), group in groups.items():
        by_method = {}
        for row in group:
            by_method.setdefault(row["method"], []).append(row)
        scan_times = [r["call_s"] for r in sorted(by_method["scan"], key=lambda r: r["case"])]
        python_times = ([r["call_s"] for r in sorted(by_method["scan_python"],
                                                     key=lambda r: r["case"])]
                        if "scan_python" in by_method else None)
        for method, method_rows in by_method.items():
            method_rows.sort(key=lambda r: r["case"])
            times = [r["call_s"] for r in method_rows]
            speedup, low, high = paired_speedup(scan_times, times,
                                                config["bootstrap_resamples"],
                                                config["bootstrap_seed"])
            row = {
                "experiment": experiment, "n": n, "condition": condition,
                "method": method, "cases": len(method_rows),
                "mean_bits": float(np.mean([r["total_bits"] for r in method_rows])),
                "agreement_rate": float(np.mean([r["agrees_with_scan"] for r in method_rows])),
                "feasible_rate": float(np.mean([r["feasible"] for r in method_rows])),
                "median_call_s": float(np.median(times)),
                "median_setup_s": float(np.median([r["setup_s"] for r in method_rows])),
                "speedup_vs_scan": speedup, "speedup_ci_low": low, "speedup_ci_high": high,
            }
            if config.get("scan_python_max_n", 0) > 0:
                if python_times is None:
                    row.update(speedup_vs_scan_python="NA", python_ci_low="NA",
                               python_ci_high="NA")
                else:
                    row.update(zip(("speedup_vs_scan_python", "python_ci_low",
                                    "python_ci_high"),
                                   paired_speedup(python_times, times,
                                                  config["bootstrap_resamples"],
                                                  config["bootstrap_seed"])))
            summary.append(row)
    return summary


def print_summary(summary):
    """Print one line per size/condition: times, heap speed-up and agreement.

    summary: rows from summarize(). Shows both methods at a glance after a run.
    """
    by_key = {(r["experiment"], r["n"], r["condition"], r["method"]): r for r in summary}
    with_python = any("speedup_vs_scan_python" in r for r in summary)
    print(f"\n{'experiment':<10}{'N':>7}{'budget':>9}{'bits':>8}{'scan ms':>10}"
          f"{'heap ms':>10}{'speed-up (95% CI)':>22}{'agree':>7}"
          + (f"{'vs Python scan':>24}" if with_python else ""))
    for (experiment, n, condition, method), heap in by_key.items():
        if method != "heap":
            continue
        scan = by_key[(experiment, n, condition, "scan")]
        speedup = (f"{heap['speedup_vs_scan']:.2f}× [{heap['speedup_ci_low']:.2f}, "
                   f"{heap['speedup_ci_high']:.2f}]")
        print(f"{experiment:<10}{n:>7}{condition!s:>9}{heap['mean_bits']:>8.0f}"
              f"{scan['median_call_s'] * 1e3:>10.3f}{heap['median_call_s'] * 1e3:>10.3f}"
              f"{speedup:>22}{heap['agreement_rate']:>7.0%}", end="")
        python = heap.get("speedup_vs_scan_python", "NA")
        if with_python and python != "NA":
            print(f"{python:>9.2f}× [{heap['python_ci_low']:.2f}, "
                  f"{heap['python_ci_high']:.2f}]", end="")
        print()


def write_csv(path, rows):
    """Write a list of dicts to a CSV file, one column per key of the first row."""
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Read the config named on the command line, run everything, save outputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="path to a JSON config")
    config_path = Path(parser.parse_args().config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    gap = db_to_ratio(config["gap_db"])
    out = Path("results") / config["name"]
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    rows = []
    # Main comparison: every size at the standard budget.
    for n in config["sizes"]:
        methods = ["scan", "heap"]
        if n <= config["ablation_max_n"]:
            methods.append("heap_rebuild")
        if n <= config.get("scan_python_max_n", 0):
            methods.append("scan_python")
        for case in range(config["cases_per_setting"]):
            rows += run_case("main", n, case, config["energy_per_tone"], methods, config, gap)
        print(f"main  N={n:>6}: done ({time.perf_counter() - start:.0f} s)")

    # Stress (optional): one large size, with the budget conditions in the config.
    stress = config.get("stress", {"conditions": []})
    for condition in stress["conditions"]:
        for case in range(config["cases_per_setting"]):
            rows += run_case("stress", stress["n"], case, condition, ["scan", "heap"],
                             config, gap)
        print(f"stress {condition!s:>8}: done ({time.perf_counter() - start:.0f} s)")

    summary = summarize(rows, config)
    write_csv(out / "cases.csv", rows)
    write_csv(out / "summary.csv", summary)

    # Representative channel for the example figure (optional).
    if "representative" in config:
        rep = config["representative"]
        g, _ = make_channel(rep["n"], case_seed(config["split_seed"], rep["n"], rep["case"]),
                            config["channel"])
        bits = allocate_heap(g, config["energy_per_tone"] * rep["n"], gap,
                             config["bmax"]).bits
        write_csv(out / "representative.csv", [
            {"freq_ghz": f, "g_db": 10 * np.log10(gi), "bits": int(b)}
            for f, gi, b in zip(subcarrier_frequencies(rep["n"],
                                                       config["channel"]["max_freq_ghz"]),
                                g, bits)])

    info = {"config": config, "python": platform.python_version(),
            "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(),
            "command": " ".join(sys.argv), "run_time_s": round(time.perf_counter() - start, 1)}
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    make_figures(out)
    print_summary(summary)
    print(f"\nSaved results and figures in {out}/ ({info['run_time_s']} s)")


if __name__ == "__main__":
    main()
